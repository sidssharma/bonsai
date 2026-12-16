# Free AI Coding Team: Bonsai 27B on Colab + smolagents

A team of AI agents (boss, planner, coder, tester) that runs on your laptop. The model behind it, Bonsai 27B, runs on a free Google Colab T4 GPU. Total cost: $0.

Watch the video: [VIDEO LINK]

## How it works

```
Laptop (smolagents team) ──HTTPS + API key──► Cloudflare tunnel ──► auth proxy ──► llama-server (Bonsai 27B, T4)
```

## 1. Start the brain (Colab)

1. Open `bonsai_free_agent_server.ipynb` in Google Colab.
2. Runtime → Change runtime type → **T4 GPU**.
3. Run the cells top to bottom:
   - **Cell 2** checks the runtime and GPU.
   - **Cell 3** downloads the model and builds the server (this is the slow one).
   - **Cell 4** starts the server and finds the biggest context that fits.
   - **Cells 5 and 6** add the API-key lock and the tunnel, then print your settings.
   - **Cells 7–9** run the speed test and tool-calling check; cell 9 is optional.
4. Copy the `export ...` line that cell 6 prints.

**Keep the URL and key private.** Anyone with both can use your GPU session. Rerun cell 5 to get a new key.

## 2. Run the team (your laptop)

```bash
python3 -m venv .venv
./.venv/bin/pip install smolagents openai pytest
export TUNNEL_BASE_URL="https://<your-tunnel>.trycloudflare.com/v1" TUNNEL_KEY="<your key>" MODEL_ID="<model from cell 6>"
./.venv/bin/python team.py
```

Each run copies `example_project/` to `workspace/` first, so every run starts from the same broken shopping cart (3 of 5 tests failing). The agents only edit files inside `workspace/`. Nothing the model writes runs as code; the only thing that runs is `pytest`.

## Use it on your own project

Replace `example_project/` with your own code and tests, and update `example_project/TASK_PROMPT.md`.

## Limits

- Free Colab can disconnect or time out, and the GPU you get can vary.
- The context window is about 16k tokens on a T4, so keep projects and prompts small.
- It's slower than paid APIs.

## Files

- `bonsai_free_agent_server.ipynb`: the Colab notebook
- `make_notebook.py`: generates the notebook
- `team.py`: the agent team
- `example_project/`: the broken shopping-cart project used in the video

## License

MIT. See `LICENSE`. The Bonsai model and the other libraries keep their own licences.
