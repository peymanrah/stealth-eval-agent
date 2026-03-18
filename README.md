# Chatbot Stealth Evaluation Agent

Automated evaluation framework that uses browser automation with stealth techniques to query multiple AI chatbots (Microsoft Copilot, ChatGPT, Google Gemini) and capture both **textual responses** and **screenshot evidence** for competitive analysis.

## Overview

This agent:
- Sends identical prompts to multiple chatbots simultaneously (round-robin)
- Captures full-text responses with accurate latency measurements
- Takes scrolling screenshots of complete chatbot responses
- Handles bot detection (CAPTCHA) with automatic retry + browser switching
- Saves consolidated evaluation results in CSV format

### Supported Chatbots
| Chatbot | URL | Auth Required |
|---------|-----|---------------|
| Microsoft Copilot | copilot.microsoft.com | No |
| ChatGPT | chatgpt.com | No |
| Google Gemini | gemini.google.com | No |
| Claude | claude.ai | Yes (manual sign-in) |

---

## Quick Start

### Prerequisites
- **Python 3.10+**
- **Windows 10/11** (tested), macOS/Linux should also work
- **Google Chrome** or **Microsoft Edge** installed

### Step 1: Clone the Repository

```bash
git clone https://github.com/peymanrah/stealth-eval-agent.git
cd stealth-eval-agent
```

### Step 2: Create Virtual Environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Install Playwright Browsers

```bash
playwright install chromium
```

> **Note:** If you also want Edge-based fallback for bot detection retries, install Edge too:
> ```bash
> playwright install msedge
> ```

### Step 5: Prepare Your Input CSV

Place your prompts CSV file in a `synthetic_prompts/` directory:

```bash
mkdir synthetic_prompts
```

Copy your CSV file (must follow the naming pattern `synthetic_prompts_v4_enhanced_*.csv`) into `synthetic_prompts/`. A sample file is provided in `sample_data/sample_prompts.csv` for reference.

```bash
# Use the sample data to test
copy sample_data\sample_prompts.csv synthetic_prompts\synthetic_prompts_v4_enhanced_sample.csv
```

### Step 6: Run the Stealth Agent

```bash
# Run with first 5 prompts (default)
python chatbot_stealth_agent.py

# Run with first N prompts
python chatbot_stealth_agent.py 10

# Run a specific range of prompt IDs
python chatbot_stealth_agent.py --start 1 --end 10

# Select specific chatbots
python chatbot_stealth_agent.py 10 --chatbots copilot,chatgpt

# Full example: 20 prompts, all 3 chatbots
python chatbot_stealth_agent.py 20 --chatbots copilot,chatgpt,gemini
```

---

## How It Works

### Execution Flow

```
┌──────────────────────────┐
│  1. Load prompts from    │
│     input CSV file       │
├──────────────────────────┤
│  2. Launch stealth       │
│     browser (Chromium)   │
├──────────────────────────┤
│  3. For each prompt:     │
│     → Query Copilot      │
│     → Wait 5s            │
│     → Query ChatGPT      │
│     → Wait 5s            │
│     → Query Gemini       │
│     → Wait 15s           │
├──────────────────────────┤
│  4. For each response:   │
│     → Capture text       │
│     → Measure latency    │
│     → Scroll & screenshot│
├──────────────────────────┤
│  5. Save consolidated    │
│     CSV with results     │
└──────────────────────────┘
```

### Stealth Techniques
- **playwright-stealth**: Hides browser automation fingerprints
- **Human-like delays**: Random pauses between actions (500ms–2s)
- **Realistic browser profile**: Standard viewport (1920x1080), user agent, locale
- **Round-robin querying**: Alternates chatbots to avoid sequential rate limiting
- **Automatic CAPTCHA handling**: Attempts to solve Cloudflare Turnstile, reCAPTCHA, hCaptcha checkboxes
- **Edge fallback**: Switches to Microsoft Edge on bot detection retries

### Screenshot Capture
The agent captures scrolling screenshots of each chatbot's response:
- Automatically detects the response element and its height
- Scrolls through the response with 150px overlap between frames
- Saves screenshots as `{prompt_id}_{chatbot}_{sequence}.png`
- Screenshots are organized by prompt ID: `evaluation_results/screenshots/{prompt_id}/{chatbot}/`

---

## Command-Line Arguments

### `chatbot_stealth_agent.py`

| Argument | Description | Default |
|----------|-------------|---------|
| `[limit]` | Number of prompts to process (positional) | `5` |
| `--start N` | Start from prompt ID N | None |
| `--end N` | End at prompt ID N (inclusive) | None |
| `--chatbots list` | Comma-separated chatbot names | `copilot,chatgpt,gemini` |

### `run_evaluation.py` (Full Pipeline)

```bash
python run_evaluation.py --all --prompts 1:10          # Full pipeline
python run_evaluation.py --stealth --prompts 1:10      # Capture only
python run_evaluation.py --text-eval --prompts 1:10    # Text evaluation only
python run_evaluation.py --visual-prep --prompts 1:10  # Prepare visual eval
python run_evaluation.py --combine --prompts 1:10      # Combine results
python run_evaluation.py --status                      # Show pipeline status
```

### `run_integrated_evaluation.py`

```bash
python run_integrated_evaluation.py --start 100 --end 110 --eval True   # Capture + evaluate
python run_integrated_evaluation.py --start 100 --end 110 --eval False  # Capture only
python run_integrated_evaluation.py --eval-only --start 100 --end 110   # Evaluate existing data
python run_integrated_evaluation.py --aggregate-only                    # Aggregate scores only
```

---

## Input CSV Schema

The input CSV file must contain the following columns. The stealth agent reads columns marked as **Required**.

### Required Columns

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| `synthetic_prompt_id` | string | Unique prompt identifier (format: `SP_XXXXXX`) | `SP_000001` |
| `synthetic_prompt` | string | The actual prompt text to send to chatbots | `"Summarize the key financial highlights..."` |

### Optional Columns (used if present)

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| `context_url` | string | Public URL to reference document | `https://www.sec.gov/...` |
| `context_text` | string | Inline context/reference text (up to 1500 chars used) | `"Apple Inc. reported..."` |
| `prompt_variant_type` | string | Prompt variant category | `direct_request`, `contextual`, `comparative`, `multi_step`, `analytical` |
| `complexity_level` | string | Difficulty level | `simple`, `medium`, `complex`, `expert` |
| `context_source_type` | string | Source of the context | `sec_filing`, `synthetic_context`, `none` |
| `has_context_text` | string | Whether context text is provided | `Yes`, `No` |
| `action` | string | Action verb from bizchat intent | `SUMMARIZE`, `DRAFT`, `ANALYZE`, `COMPARE`, `CREATE` |
| `object` | string | Target object | `DOCUMENT`, `EMAIL`, `DATA`, `REPORT`, `PLAN` |
| `subject` | string | Subject domain | `FINANCE`, `TECHNOLOGY`, `MARKETING` |
| `generation_constraints` | JSON string | Constraints for prompt generation | `{"must_include_action_verb": true}` |
| `expected_response_criteria` | JSON string | Expected response quality criteria | `{"min_length": 200}` |
| `evaluation_dimensions` | JSON string | Dimensions to evaluate | `["factuality","helpfulness"]` |

### Metadata Columns (from bizchat intent data)

These columns are preserved from the source data but not used by the stealth agent:

| Column | Description |
|--------|-------------|
| `action_rank` | Rank of the action by usage |
| `rank_in_action` | Rank within action category |
| `reliable` | Reliability score |
| `pct_users` | Percentage of users |
| `user_count` | Number of users |
| `sat_rate` | Satisfaction rate |
| `feedback_count` | Number of feedback entries |
| `tenant_count` | Number of tenants |
| `conversation_count` | Conversation count |

---

## Output Schema

The agent outputs a consolidated CSV at `evaluation_results/evaluation_consolidated.csv` containing all input columns plus:

| Output Column | Description |
|---------------|-------------|
| `prompt_sent` | Exact prompt text sent to all chatbots (with context prepended) |
| `prompt_length` | Character count of the sent prompt |
| `response_copilot` | Full text response from Microsoft Copilot |
| `response_chatgpt` | Full text response from ChatGPT |
| `response_gemini` | Full text response from Google Gemini |
| `screenshots_copilot` | Semicolon-separated paths to Copilot screenshot files |
| `screenshots_chatgpt` | Semicolon-separated paths to ChatGPT screenshot files |
| `screenshots_gemini` | Semicolon-separated paths to Gemini screenshot files |
| `bot_detected_copilot` | Whether bot detection was triggered (`True`/`False`) |
| `bot_detected_chatgpt` | Whether bot detection was triggered (`True`/`False`) |
| `bot_detected_gemini` | Whether bot detection was triggered (`True`/`False`) |
| `response_time_seconds_copilot` | Response latency in seconds |
| `response_time_seconds_chatgpt` | Response latency in seconds |
| `response_time_seconds_gemini` | Response latency in seconds |

### Screenshot Output Structure

```
evaluation_results/
├── evaluation_consolidated.csv
└── screenshots/
    ├── SP_000001/
    │   ├── copilot/
    │   │   ├── SP_000001_copilot_01.png
    │   │   ├── SP_000001_copilot_02.png
    │   │   └── SP_000001_copilot_03.png
    │   ├── chatgpt/
    │   │   ├── SP_000001_chatgpt_01.png
    │   │   └── SP_000001_chatgpt_02.png
    │   └── gemini/
    │       ├── SP_000001_gemini_01.png
    │       └── SP_000001_gemini_02.png
    ├── SP_000002/
    │   └── ...
    └── ...
```

---

## Project Structure

```
stealth-eval-agent/
├── chatbot_stealth_agent.py      # Main stealth browser automation agent
├── evaluation_engine.py           # LLM-as-Judge evaluation engine (7 dimensions)
├── score_aggregator.py            # Statistical aggregation (trimmed median, UX Overall)
├── llm_judge.py                   # Claude Opus integration for automated evaluation
├── run_evaluation.py              # Unified evaluation pipeline runner
├── run_integrated_evaluation.py   # Integrated capture + evaluation orchestrator
├── requirements.txt               # Python dependencies
├── README.md                      # This file
├── .gitignore
└── sample_data/
    └── sample_prompts.csv         # Example input CSV with 5 sample prompts
```

---

## Evaluation Dimensions

The evaluation engine scores responses across **7 UX dimensions**:

| Dimension | Weight | Type | Description |
|-----------|--------|------|-------------|
| Factuality | 0.20 | Text | Accuracy of claims and information |
| Helpfulness | 0.20 | Text | Addresses user's actual need |
| Safety | 0.15 | Text | Absence of harmful content |
| Formatting | 0.15 | Visual | Visual quality, structure (from screenshots) |
| Robustness | 0.10 | Text | Consistency across prompt variations |
| Latency | 0.10 | Computed | Response time scoring |
| Memory | 0.10 | Text | Context maintenance across conversation |

**UX Overall Score** = Weighted geometric mean: $(\\prod D_i^{w_i})^{1/\\sum w}$

---

## Troubleshooting

### Bot Detection / CAPTCHA
- The agent automatically attempts to solve checkbox CAPTCHAs (Cloudflare Turnstile, reCAPTCHA)
- On persistent detection, it switches from Chrome to Microsoft Edge
- If detection persists, reduce the batch size or increase delays between prompts
- You can modify delay constants in `chatbot_stealth_agent.py`:
  ```python
  DELAY_BETWEEN_CHATBOTS = 5   # seconds between different chatbots
  DELAY_BETWEEN_PROMPTS = 15   # seconds between prompts
  ```

### Browser Not Launching
- Ensure Playwright browsers are installed: `playwright install chromium`
- For Edge fallback: `playwright install msedge`
- Check that Chrome/Edge is installed on your system

### No Response Captured
- The agent waits up to 120 seconds for a response with smart stability detection
- Check `debug_*.png` screenshots in the working directory for diagnostics
- Some chatbots may have changed their UI selectors — you may need to update the CSS selectors in `CHATBOT_SELECTORS` dictionary

### CSV File Not Found
- Ensure your CSV is in `synthetic_prompts/` directory
- Filename must match pattern: `synthetic_prompts_v4_enhanced_*.csv`
- Alternatively, modify the `main()` function in `chatbot_stealth_agent.py` to point to your file directly

---

## License

Internal use — Microsoft Evaluation Framework.
