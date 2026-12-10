import { useCallback, useEffect, useRef, useState } from "react";
import "./App.css";

const BACKEND_URL = "http://127.0.0.1:8000";

const KEY_TO_ACTION = {
  w: "MOVE_FORWARD",
  arrowup: "MOVE_FORWARD",
  a: "TURN_LEFT",
  arrowleft: "TURN_LEFT",
  s: "MOVE_BACKWARD",
  arrowdown: "MOVE_BACKWARD",
  d: "TURN_RIGHT",
  arrowright: "TURN_RIGHT",
};

export default function App() {
  const canvasRef = useRef(null);
  const videoRef = useRef(null);
  const pcRef = useRef(null);
  const dcRef = useRef(null);
  const rafRef = useRef(null);
  const pressedKeysRef = useRef(new Set());

  const [status, setStatus] = useState("disconnected");
  const [activeAction, setActiveAction] = useState("IDLE");
  const [latencyMs, setLatencyMs] = useState(null);
  const [error, setError] = useState("");

  const sendAction = useCallback((action) => {
    setActiveAction(action);
    const dc = dcRef.current;
    if (dc && dc.readyState === "open") {
      dc.send(
        JSON.stringify({
          action,
          t0: performance.now(),
        })
      );
    }
  }, []);

  const stopStream = useCallback(() => {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (dcRef.current) {
      dcRef.current.close();
      dcRef.current = null;
    }
    if (pcRef.current) {
      pcRef.current.close();
      pcRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    pressedKeysRef.current.clear();
    setActiveAction("IDLE");
    setLatencyMs(null);
    setStatus("disconnected");
  }, []);

  useEffect(() => stopStream, [stopStream]);

  // Bind W / A / S / D (and Arrow keys) to low-latency WebRTC DataChannel
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.repeat) return;
      const key = e.key.toLowerCase();
      const action = KEY_TO_ACTION[key];
      if (!action) return;

      e.preventDefault();
      pressedKeysRef.current.add(key);
      sendAction(action);
    };

    const handleKeyUp = (e) => {
      const key = e.key.toLowerCase();
      if (!KEY_TO_ACTION[key]) return;

      e.preventDefault();
      pressedKeysRef.current.delete(key);

      const remaining = Array.from(pressedKeysRef.current);
      if (remaining.length > 0) {
        const lastKey = remaining[remaining.length - 1];
        sendAction(KEY_TO_ACTION[lastKey]);
      } else {
        sendAction("IDLE");
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    window.addEventListener("keyup", handleKeyUp);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      window.removeEventListener("keyup", handleKeyUp);
    };
  }, [sendAction]);

  const drawLoop = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (video && canvas && video.readyState >= 2) {
      const ctx = canvas.getContext("2d");
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    }
    rafRef.current = requestAnimationFrame(drawLoop);
  };

  const connectWebRTC = async () => {
    setError("");
    setStatus("connecting");

    try {
      const pc = new RTCPeerConnection();
      pcRef.current = pc;

      // Low-latency unordered DataChannel (<15ms target) for W/A/S/D actions
      const dc = pc.createDataChannel("actions", {
        ordered: false,
        maxRetransmits: 0,
      });
      dcRef.current = dc;

      dc.onopen = () => {
        sendAction("IDLE");
      };

      dc.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data);
          if (msg.type === "ack" && typeof msg.t0 === "number") {
            const oneWayEstimate = Math.max(0.1, (performance.now() - msg.t0) / 2);
            setLatencyMs(oneWayEstimate.toFixed(1));
          }
        } catch {
          // Ignore non-JSON messages
        }
      };

      pc.addTransceiver("video", { direction: "recvonly" });

      pc.ontrack = (event) => {
        const video = videoRef.current;
        if (video && event.streams[0]) {
          video.srcObject = event.streams[0];
          video.play().catch(() => {});
          if (!rafRef.current) {
            rafRef.current = requestAnimationFrame(drawLoop);
          }
        }
      };

      pc.onconnectionstatechange = () => {
        setStatus(pc.connectionState);
      };

      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);

      const response = await fetch(`${BACKEND_URL}/offer`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sdp: pc.localDescription.sdp,
          type: pc.localDescription.type,
        }),
      });

      if (!response.ok) {
        throw new Error(`Signaling failed (${response.status})`);
      }

      const answer = await response.json();
      await pc.setRemoteDescription(new RTCSessionDescription(answer));
    } catch (err) {
      setError(err.message || "Failed to connect to WebRTC backend");
      stopStream();
    }
  };

  const isConnected = status === "connected";

  return (
    <main className="app">
      <header className="header">
        <h1>WorldForge Playground</h1>
        <div style={{ display: "flex", gap: "8px", alignItems: "center" }}>
          {latencyMs !== null && (
            <span
              className="status-badge connected"
              style={{
                backgroundColor: Number(latencyMs) < 15 ? "#16a34a" : "#d97706",
              }}
            >
              {latencyMs} ms
            </span>
          )}
          <span className={`status-badge ${isConnected ? "connected" : ""}`}>
            {status}
          </span>
        </div>
      </header>

      <section className="viewport">
        <video ref={videoRef} muted playsInline hidden />
        <canvas
          ref={canvasRef}
          width={320}
          height={240}
          className="world-canvas"
        />
      </section>

      <footer className="controls">
        {isConnected || status === "connecting" ? (
          <button className="btn disconnect" onClick={stopStream}>
            Disconnect
          </button>
        ) : (
          <button className="btn" onClick={connectWebRTC}>
            Connect Stream
          </button>
        )}
        <span className="hint">
          {error
            ? error
            : `Action: ${activeAction} | Press W / A / S / D to control`}
        </span>
      </footer>
    </main>
  );
}