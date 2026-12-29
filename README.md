# Structura

**Turn messy text into clean, validated data with a free local model.**

Structura makes a local language model, run with [Ollama](https://ollama.com),
return data that **always** matches a Pydantic model. The Pydantic model *is*
the prompt, and Pydantic validation checks everything that comes back. When an
answer is wrong, Structura tells the model exactly what failed and asks again.
The app runs on your own computer: no API keys, no accounts, nothing sent
to the cloud. Based on Pydantic's article
[How to Use Pydantic for LLMs](https://pydantic.dev/articles/llm-intro).

**Live demo:** [pydantic-llm-playground.streamlit.app](https://pydantic-llm-playground.streamlit.app/)
shows the same page with prepared examples and a mock model, so there is nothing to install.

[![Structura's live demo: conversation on the left, validated output on the right](docs/screenshots/live-demo.png)](https://pydantic-llm-playground.streamlit.app/)

## Features

| | |
|---|---|
| **Schema-enforced output** | `StructuraAgent.run(prompt, ResponseModel)` returns a valid instance of your Pydantic model, or a clear error |
| **Validated tools** | `@tool(output_model=...)`: arguments from the model and data returned by the tool are both validated |
| **Retry on errors** | Bad JSON, schema/validator failures and cut-off answers are re-asked with the exact Pydantic errors |
| **Failure log** | Every failure is written as one JSON line to `validation_failures.jsonl` |
| **Web app** | Type text, see the output as a card, raw JSON, a step-by-step validation trace and the schema |
| **Live demo** | The same page online, with prepared examples answered by a mock model |
| **Local and private** | Uses the Ollama models you've downloaded, such as `qwen3:1.7b` or `qwen3:4b` |

## Hosted demo

The [live demo](https://pydantic-llm-playground.streamlit.app/) shows the same page as the
local app. There is no model online, so it answers its example prompts with **mock
responses** written in advance, including the mistakes models typically make.
Everything after the model is the real Structura engine: JSON extraction, Pydantic
validation, tool checks and correction messages. It needs no API key, paid service
or secret, and it doesn't save what visitors type.

| Output schema | Example prompt | What it shows |
|---|---|---|
| Person profile | Alex is a software engineer… | A number written as text, then corrected |
| | Priya Nair has worked… | An answer that isn't JSON, then one that is cut off |
| | Sam has been a chef… | A model that never gets it right: a clear error, no bad data |
| | Maria Lopez is a nurse. | Valid on the first try, with missing facts left empty |
| Python packages | Who wrote pydantic and fastapi? | A bad tool argument, then a name that breaks a rule |
| | Tell me about flask… | Three tool calls, valid on the first try |
| Search query | papers about protein folding… | Dates the wrong way round |
| | climate change articles… | A date that doesn't exist |

Open **Checks** after each one to see the raw answers, the errors and the
correction message. Any other prompt gets a note that the demo has no live model.

Run the demo on your own computer:

```bash
pip install -r demo/requirements.txt
streamlit run demo/streamlit_app.py
```

To use a real model, follow the quick start below.

## Quick start

1. **Install Ollama** from https://ollama.com/download and open it once
   (on a Mac, a llama icon appears in the menu bar).
2. **Download a model** (once):
   ```bash
   ollama pull qwen3:4b      # 2.5 GB, the default
   ollama pull qwen3:1.7b    # 1.4 GB, faster; good on a MacBook Air
   ```
3. **Get Structura and start it:**
   ```bash
   git clone https://github.com/gauthaminp/pydantic-llm-playground.git
   cd pydantic-llm-playground
   pip install -r requirements.txt
   python3 app.py
   ```

Your browser opens at http://127.0.0.1:8000. Click one of the example prompts
to try it. Press **Ctrl+C** in the Terminal to stop.

## Screenshots

These show the local app. The live demo has the same page and tabs, with "Mock model"
in the Model menu.

### Start page
Pick an output schema and one of your Ollama models, then type text or click an example.

![Start page with example prompts](docs/screenshots/start.png)

### Formatted
The validated fields as a readable card. Lists become tags. The footer shows
whether the schema passed on the first try or after the agent fixed something.

![Formatted output](docs/screenshots/formatted.png)

### JSON
The exact object that passed Pydantic validation. The copy button (top right)
copies it.

![JSON output](docs/screenshots/json.png)

### Checks
Every step of the run: your prompt, the model's raw answer, each validation
failure, and the correction message sent back to the model.

![Validation checks](docs/screenshots/checks.png)

### Schema
The JSON schema the model was given, generated from the Pydantic model.

![JSON schema](docs/screenshots/schema.png)

### Tool calls
The **Python packages** schema uses a `lookup_package` tool. Bad tool arguments
are caught and sent back to the model as errors, and every tool call shows up in
**Checks**.

| Output | Checks |
|---|---|
| ![Packages output](docs/screenshots/packages.png) | ![Tool call checks](docs/screenshots/tool-checks.png) |

## Using the app

This describes the local app. The [hosted demo](#hosted-demo) works the same way, but
answers only its prepared examples.

* **Conversation** (left): paste or type text, or click an example. Each answer
  says whether it was valid on the first try or how many issues the agent fixed.
  Click any answer to show its output on the right.
* **Output** (right): **Formatted**, **JSON**, **Checks** and **Schema** tabs, with
  a footer that says "Schema valid", "Schema valid after N attempts" or "Schema not satisfied".
* **Output schema** menu:
  * **Person profile** (`PersonProfile`): name, job role, years of experience, skills
  * **Python packages** (`Packages`): package names and authors, checked with a tool
  * **Search query** (`SearchQuery`): a rewritten query, a date range and allowed domains
* **Model** menu: the Ollama models downloaded on your computer. The green dot
  means Ollama is running. Download another with `ollama pull <model>` and reload the page.
* **+** starts a new conversation; the moon button switches light / dark.
* Press **■** (where the send arrow was) to stop a slow answer.

Nothing is saved, apart from validation failures in `validation_failures.jsonl`.

### Speed tips
* Structura switches qwen3's "thinking" off, which makes answers several times faster.
* The first answer after starting Ollama is slower while the model loads.
* Each model reply has a 90 second limit and a whole answer (with retries) 150
  seconds. Change the per-reply limit with `OLLAMA_TIMEOUT=120 python3 app.py`.
* Use a different default model with `OLLAMA_MODEL=qwen3:1.7b python3 app.py`.
* Long conversations get slower on small models; click **+** to start fresh.

### Add your own schema

1. Add a Pydantic model to `schemas/models.py`:
   ```python
   class Invoice(BaseModel):
       vendor: str
       total: float = Field(ge=0)
       due_date: datetime.date | None = None
   ```
2. Import it in `app.py` and add an entry to `SCHEMAS`:
   ```python
   "Invoice": {
       "model": Invoice,
       "label": "Invoice",
       "tools": [],
       "system": "You extract invoice details from the user's text.",
       "examples": ["Invoice from Acme Ltd, total $1,250, due 2027-01-15"],
   },
   ```
3. Restart `python3 app.py`. It appears in the Output schema menu.
4. The hosted demo lists it too, so [add at least one example](#deploy-the-demo) for it there.

## Project layout

```
app.py              Web server and API (python3 app.py)
web/index.html      The page: conversation + Output panel
structura_engine/
  agent.py          StructuraAgent: tool loop + validate + re-ask
  ollama_backend.py OllamaBackend: talks to Ollama on your computer
  llm.py            LLMBackend protocol, LLMResponse
  tools.py          Tool / @tool with validated input and output
  parsing.py        extract_json: handles ```json fences, <think> tags and prose around JSON
  logging_utils.py  ValidationLogger (JSONL + logging)
  testing.py        ScriptedBackend: fake model for tests
schemas/
  models.py         PersonProfile, plus Packages / SearchQuery from the article (+ validators)
  run_example.py    Example run from Python code, with a lookup_package tool
demo/
  streamlit_app.py  Shows web/index.html inside Streamlit
  bridge.js         Connects the page to Python in place of the local web server
  replay.py         Runs the engine on mock responses
  recordings.json   The mock responses
  requirements.txt  What the hosted demo installs
tests/              Offline tests (agent, Ollama backend, web server, hosted demo)
docs/screenshots/   Images used in this README
```

## Using the engine in your own code

```python
from pydantic import BaseModel, Field
from structura_engine import StructuraAgent, OllamaBackend, ValidationLogger, tool

class LookupArgs(BaseModel):
    name: str

class PackageInfo(BaseModel):          # what we accept from the tool
    name: str
    author: str = Field(min_length=1)

class Answer(BaseModel):               # what we accept from the model
    packages: list[PackageInfo]

@tool(output_model=PackageInfo)
def lookup_package(args: LookupArgs) -> dict:
    """Look up a package's author."""
    return registry_api.get(args.name)

agent = StructuraAgent(
    OllamaBackend("qwen3:4b"),
    tools=[lookup_package],
    max_retries=2,
    validation_logger=ValidationLogger("validation_failures.jsonl"),
)
result = agent.run("Who wrote pydantic and fastapi?", Answer)
result.output      # Answer instance, guaranteed valid
result.attempts    # 1 = valid on first try
result.failures    # every logged failure for this run
```

Try the example script:

```bash
python3 schemas/run_example.py                    # scripted offline model, no Ollama needed
python3 schemas/run_example.py --ollama qwen3:4b  # your local model
```

### How a run works

1. A filled-in example of the response model goes in the system prompt, and
   its JSON schema is sent to Ollama as `response_format`, so the model's
   output is constrained to that shape.
2. If the model calls a tool:
   * arguments fail `input_model` → `is_error` tool result with the errors (logged as `tool_input`)
   * tool raises → `is_error` tool result with the exception
   * return value fails `output_model` → `is_error` result telling the model not to trust it
     (logged as `tool_output`), or raise if `raise_on_tool_output_error=True`
3. The final text goes through `extract_json` then `ResponseModel.model_validate`.
   On failure the error is logged (`parse`, `schema` or `truncated`) and the
   model gets a follow-up message listing each `field.path: message`, then tries again.
4. After `max_retries` re-asks, `MaxRetriesExceeded` is raised with all failures.
   A refusal raises `ModelRefusal`.

### Failure log format

```json
{"ts": "2026-12-07T20:55:01+00:00", "run_id": "3f9c1a2b4d5e", "stage": "schema",
 "attempt": 1, "target": "Packages",
 "errors": [{"loc": ["packages", 0, "name"], "msg": "Value error, package name must be lowercase", "type": "value_error"}],
 "raw": "Sure! ```json {...} ```"}
```

Stages: `parse`, `schema`, `truncated`, `tool_input`, `tool_output`, `unknown_tool`, `refusal`.

## Deploy the demo

[Streamlit Community Cloud](https://streamlit.io/cloud) hosts public apps for free.

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with the GitHub
   account that owns this repository.
2. Click **Create app**, then **Yup, I have an app**.
3. Fill in the form:

   | Field | Value |
   |---|---|
   | Repository | `gauthaminp/pydantic-llm-playground` |
   | Branch | `main` |
   | Main file path | `demo/streamlit_app.py` |
   | App URL | any free name you like |

4. Under **Advanced settings**, choose Python 3.12. Leave **Secrets** empty.
5. Click **Deploy**. It takes a few minutes the first time.
6. If your address is different, update the **Live demo** line at the top of this README.

Streamlit installs `demo/requirements.txt` because it sits next to the main file.
Later pushes to `main` update the app by themselves. An app without visitors goes
to sleep, and the next visitor can wake it with one click.

To add an example, add an entry to `demo/recordings.json` and its expected result
to `EXPECTED` in `tests/test_demo.py`.

## Running the tests

```bash
pip install -r requirements.txt -r demo/requirements.txt
pytest -q tests
```

GitHub Actions runs the same tests on every pull request and every push to `main`.

The tests run offline, so Ollama doesn't need to be running. The local app is tested
with a scripted pretend model (`tests/demo_model.py`) and the hosted demo with its
own mock responses (`demo/recordings.json`).
