# WorldForge (ByteSize-4)

**Action-Conditioned Generative World Model Simulator** built for the *Infotact Solutions – Frontier Generative AI Engineering* internship.

WorldForge replaces traditional 3D physics engines with an Action-Conditioned Diffusion Transformer (DiT) that streams real-time, action-controlled video frames to a React browser UI via WebRTC.

## Repository Structure

```text
worldforge-ai/
├── .gitignore          # Ignores node_modules/, venv/, *.pt, *.pth, *.mp4, data/, .env
├── README.md
├── frontend/           # Member 1: React + Canvas WebRTC Playground
├── backend/            # Member 2: Python aiortc + FastAPI server
└── ml_pipeline/        # Members 3 & 4: Dataset scripts, VAE, DiT Colab notebooks (.ipynb)
```

## Branching Strategy

- Never push directly to `main`.
- Use feature branches (`feat/frontend-ui`, `feat/webrtc-backend`, `feat/vae-data`, `feat/dit-model`) and merge via Pull Requests.
