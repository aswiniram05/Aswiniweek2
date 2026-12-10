"""FastAPI + aiortc WebRTC signaling server for WorldForge."""

import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from aiortc import RTCPeerConnection, RTCSessionDescription

from video_track import DummyWorldTrack

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("worldforge.backend")

pcs: set[RTCPeerConnection] = set()


class OfferPayload(BaseModel):
    sdp: str
    type: str


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    for pc in list(pcs):
        await pc.close()
    pcs.clear()


app = FastAPI(title="WorldForge WebRTC Backend", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "worldforge-backend"}


@app.post("/offer")
async def offer(payload: OfferPayload) -> dict[str, str]:
    pc = RTCPeerConnection()
    pcs.add(pc)
    world_track = DummyWorldTrack()

    @pc.on("connectionstatechange")
    async def on_connectionstatechange() -> None:
        logger.info("WebRTC connection state: %s", pc.connectionState)
        if pc.connectionState in ("failed", "closed", "disconnected"):
            await pc.close()
            pcs.discard(pc)

    @pc.on("datachannel")
    def on_datachannel(channel) -> None:
        logger.info("DataChannel opened: %s", channel.label)

        @channel.on("message")
        def on_message(message: str) -> None:
            try:
                data = json.loads(message)
                action = data.get("action", "IDLE")
                world_track.set_action(action)

                # Echo client timestamp immediately to measure <15ms RTT
                if "t0" in data and channel.readyState == "open":
                    channel.send(json.dumps({
                        "type": "ack",
                        "action": action,
                        "t0": data["t0"],
                    }))
            except json.JSONDecodeError:
                # Fallback if raw string action is sent
                world_track.set_action(message.strip())

    await pc.setRemoteDescription(
        RTCSessionDescription(sdp=payload.sdp, type=payload.type)
    )
    pc.addTrack(world_track)

    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return {
        "sdp": pc.localDescription.sdp,
        "type": pc.localDescription.type,
    }