# LinkedIn Icebreaker Bot: Solution Notes

This is the completed solution to the IBM Skills Network guided project **"Build an AI Icebreaker Bot with LlamaIndex & IBM Granite"**.

The bot takes a LinkedIn profile, indexes it with a retrieval-augmented generation (RAG) pipeline, and then:

1. generates **3 interesting facts** about the person's career or education, to use as icebreakers
2. answers **follow-up questions** about the profile, using only what the profile says

You can use it from the command line (`main.py`) or in a Gradio web app (`app.py`).

> **Note:** Proxycurl, the LinkedIn data API this project was written for, shut down in February 2025. The solution therefore uses **mock profile data** whenever no API key is given. The API code is kept so it can be adapted to another provider.

---

## Tech stack

| Part | Tool |
|---|---|
| RAG framework | LlamaIndex (`llama-index-core` 0.11.8) |
| LLMs | `ibm/granite-4-h-small` (default) and `meta-llama/llama-4-maverick-17b-128e-instruct-fp8` via IBM watsonx.ai |
| Embeddings | `ibm/granite-embedding-278m-multilingual` (768 dimensions, 512 max input tokens) |
| Vector store | LlamaIndex in-memory `VectorStoreIndex` |
| Web UI | Gradio 4.44.1 |
| Data | Mock LinkedIn profile JSON (Proxycurl API code kept for reference) |

---

## How the RAG pipeline works

```
LinkedIn profile JSON
        │  1. Load     data_extraction.extract_linkedin_profile()
        ▼
Cleaned profile dict
        │  2. Split    data_processing.split_profile_data()      → SentenceSplitter(chunk_size=500)
        ▼
Text nodes (chunks)
        │  3. Index    data_processing.create_vector_database()  → watsonx embeddings
        ▼
VectorStoreIndex  ──  verify_embeddings() checks every node has a vector
        │  4. Query    query_engine.generate_initial_facts() / answer_user_query()
        ▼
Top 5 similar chunks + prompt template → watsonx LLM → answer
```

1. **Load:** fetches the mock profile JSON (or calls the API if a key is given), removes empty values and unwanted fields (`people_also_viewed`, `certifications`, group profile pictures).
2. **Split:** turns the profile into a JSON string and splits it into ~500-character nodes.
3. **Index:** embeds each node with the Granite embedding model and stores it in a `VectorStoreIndex`.
4. **Query:** retrieves the 5 most similar chunks and fills them into a prompt template. The LLM must answer from that context only, and says "I don't know" when the profile doesn't have the answer.

### Why `WatsonxChatLLM`?

watsonx.ai has a text-generation API (continues a plain string) and a chat API (takes role-tagged messages). Instruct models such as Llama 4 only answer properly through the chat format. `WatsonxChatLLM` (in `llm_interface.py`) extends LlamaIndex's `WatsonxLLM` so that it:

- reports itself as a chat model, so the query engine sends prompts through `chat()`
- calls the watsonx.ai chat API with `temperature`, `max_tokens` and `top_p`

---

## Project structure

```
icebreaker/
├── app.py                    # Gradio web UI (port 5000)
├── main.py                   # Command-line interface
├── config.py                 # watsonx settings, model IDs, mock data URL, prompts
├── test_config.py            # Prints key config values to check the setup
├── requirements.txt          # Pinned dependencies
└── modules/
    ├── __init__.py           # Exposes the main functions of each module
    ├── data_extraction.py    # extract_linkedin_profile()
    ├── data_processing.py    # split_profile_data(), create_vector_database(), verify_embeddings()
    ├── llm_interface.py      # WatsonxChatLLM, create_watsonx_embedding(), create_watsonx_llm(), change_llm_model()
    └── query_engine.py       # generate_initial_facts(), answer_user_query()
```

### What each function does

| File | Function | Purpose |
|---|---|---|
| `data_extraction.py` | `extract_linkedin_profile(url, api_key, mock)` | Loads mock data or calls the API, then cleans the JSON |
| `data_processing.py` | `split_profile_data(profile)` | Splits the profile into nodes |
| | `create_vector_database(nodes)` | Embeds the nodes and builds the index |
| | `verify_embeddings(index)` | Checks that no node is missing an embedding |
| `llm_interface.py` | `create_watsonx_embedding()` | Granite embedding model (`truncate_input_tokens=512`) |
| | `create_watsonx_llm(temperature, max_new_tokens, decoding_method)` | Chat-enabled watsonx LLM |
| | `change_llm_model(model_id)` | Switches the LLM at runtime |
| `query_engine.py` | `generate_initial_facts(index)` | 3 facts, with `max_new_tokens=500` |
| | `answer_user_query(index, question)` | Q&A, with `max_new_tokens=250` and greedy decoding |
| `main.py` | `process_linkedin()`, `chatbot_interface()`, `main()` | CLI pipeline, chat loop and argument parsing |
| `app.py` | `process_profile()`, `chat_with_profile()`, `create_gradio_interface()` | Web UI with a session ID per processed profile |

---

## Configuration (`config.py`)

| Setting | Value | Meaning |
|---|---|---|
| `WATSONX_URL` | `https://us-south.ml.cloud.ibm.com` | watsonx.ai endpoint |
| `WATSONX_PROJECT_ID` | `skills-network` | Lab project, no API key needed in the lab |
| `LLM_MODEL_ID` | `ibm/granite-4-h-small` | Default LLM |
| `EMBEDDING_MODEL_ID` | `ibm/granite-embedding-278m-multilingual` | Replaces the retired `ibm/slate-125m-english-rtrvr` |
| `PROXYCURL_API_KEY` | `""` | Leave empty to use the mock data |
| `MOCK_DATA_URL` | IBM-hosted JSON file | Premade profile used by the mock option |
| `CHUNK_SIZE` | `500` | Characters per node |
| `SIMILARITY_TOP_K` | `5` | Chunks retrieved per question |
| `TEMPERATURE` / `MAX_NEW_TOKENS` | `0.0` / `500` | Default generation settings |
| `MIN_NEW_TOKENS` / `TOP_K` / `TOP_P` | `1` / `50` / `1` | Extra sampling settings (the chat API uses only `top_p`) |

`INITIAL_FACTS_TEMPLATE` and `USER_QUESTION_TEMPLATE` hold the two prompts, with `{context_str}` and `{query_str}` placeholders.

---

## Setup

In the IBM Skills Network Cloud IDE:

```bash
cd /home/project/icebreaker
python3.11 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

The lab uses Python 3.11 in `venv`. Make sure `(venv)` shows at the start of the prompt before running anything.

### Why the pinned versions?

`requirements.txt` pins `gradio==4.44.1` together with `fastapi==0.115.14` and `starlette==0.46.2`. Newer `starlette` releases (0.47 and later) changed a function signature that Gradio 4.44.1 still uses, which makes every page load fail with `TypeError: unhashable type: 'dict'` (HTTP 500). Keep these pins.

---

## Usage

Run everything from the project folder (`/home/project/icebreaker`). Running a module file directly, such as `python modules/data_extraction.py`, fails with `ModuleNotFoundError: No module named 'config'`.

### 1. Check the configuration

```bash
python test_config.py
```

### 2. Command line

```bash
python main.py --mock                                                        # use mock data
python main.py                                                               # interactive, press Enter for mock data
python main.py --mock --model meta-llama/llama-4-maverick-17b-128e-instruct-fp8   # pick a model
```

The bot prints 3 facts, then lets you ask questions. Type `exit`, `quit` or `bye` to stop.

### 3. Web interface

```bash
python app.py
```

Wait for `Running on local URL: http://0.0.0.0:5000`, then open the app with **Skills Network Toolbox → Other → Launch Application → port 5000**.

1. **Process LinkedIn Profile** tab: keep **Use Mock Data** ticked, choose a model, and click **Process Profile**.
2. **Chat** tab: ask questions such as *"What is this person's current job title?"*

Stop the server with **Ctrl+C**.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `python: command not found` | Activate the venv: `source venv/bin/activate` |
| `ModuleNotFoundError: No module named 'config'` | Run from the project folder, and only `main.py`, `app.py` or `test_config.py` |
| `Error occurred while trying to proxy ...:8888` | `app.py` isn't running on port 5000. Start it, then refresh the tab |
| HTTP 500 / `unhashable type: 'dict'` | Reinstall from `requirements.txt` to restore the pinned `starlette` |
| "Failed to retrieve profile data" | Check `MOCK_DATA_URL` in `config.py` and the network connection |
| "No profile loaded" in Chat | Process a profile on the first tab before chatting |

---

## Running outside the lab

The `skills-network` project only works inside the IBM lab. To run this elsewhere:

1. Create a watsonx.ai project and an IBM Cloud API key.
2. Set `WATSONX_PROJECT_ID` in `config.py`, and provide the API key (for example through the `WATSONX_APIKEY` environment variable).
3. Make sure `MOCK_DATA_URL` is reachable, or point it to a local copy of the profile JSON.

Never commit a real API key to GitHub.

---

## Credits

- Original lab by **Hailey Quach**, with contributions from **Wojciech "Victor" Fulmyk** (IBM Skills Network).
- Built with IBM watsonx.ai, LlamaIndex and Gradio.
