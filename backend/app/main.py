from __future__ import annotations

import csv
import io
import json
import os
import platform
import re
import statistics
import sqlite3
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import psutil
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

OLLAMA = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
DB_PATH = Path(os.getenv("AIRGAP_DB", Path(__file__).resolve().parents[1] / "airgap.db"))

app = FastAPI(
    title="AirGap API",
    version="2.0.0",
    description="Local-first SLM inference and benchmarking.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict this before exposing the API beyond localhost.
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    model: str
    prompt: str = Field(min_length=1, max_length=12000)
    temperature: float = Field(default=0.2, ge=0, le=2)
    num_predict: int = Field(default=256, ge=16, le=2048)


class BenchmarkRequest(BaseModel):
    models: list[str] = Field(min_length=1, max_length=3)
    repetitions: int = Field(default=2, ge=1, le=5)
    temperature: float = Field(default=0.2, ge=0, le=2)
    num_predict: int = Field(default=192, ge=32, le=512)
    num_ctx: int = Field(default=2048, ge=512, le=8192)


PROMPTS = [
    {
        "id": "reasoning",
        "category": "Reasoning",
        "prompt": (
            "A shop sells notebooks for $3 each and pens for $2 each. Maya "
            "buys 4 notebooks and 3 pens, then pays with a $25 bill. How much "
            "change does she receive? Explain briefly."
        ),
        "checks": ["notebook", "pen", "change"],
    },
    {
        "id": "summarization",
        "category": "Summarization",
        "prompt": (
            "Summarize in exactly three concise bullet points: Edge computing "
            "processes data near where it is generated rather than sending "
            "everything to a distant cloud. This can reduce latency and "
            "bandwidth use, improve resilience when connectivity is limited, "
            "and help keep sensitive data local. However, edge devices may "
            "have limited compute, memory, and power, and managing many "
            "distributed devices can be difficult."
        ),
        "checks": ["latency", "data", "device"],
    },
    {
        "id": "coding",
        "category": "Coding",
        "prompt": (
            "Write a Python function called is_palindrome(text) that ignores "
            "spaces, punctuation, and letter case. Include one short example "
            "call. Return code only."
        ),
        "checks": ["def", "return", "lower"],
    },
    {
        "id": "knowledge",
        "category": "Knowledge",
        "prompt": (
            "Explain the difference between RAM and persistent storage to a "
            "first-year computer science student. Give one example of each."
        ),
        "checks": ["memory", "power", "ssd"],
    },
    {
        "id": "instruction",
        "category": "Instruction following",
        "prompt": (
            "Give exactly four numbered steps for safely backing up a "
            "personal laptop. Keep each step under 15 words."
        ),
        "checks": ["1", "2", "3", "4"],
    },
]


def db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS experiments (
            id TEXT PRIMARY KEY, created_at TEXT, model TEXT, prompt_id TEXT,
            repetition INTEGER, response TEXT, ttft_ms REAL, total_ms REAL,
            tokens_per_second REAL, eval_score REAL, prompt_eval_count INTEGER,
            eval_count INTEGER, load_ms REAL, raw_json TEXT
        )
        """
    )
    conn.commit()
    return conn


async def ollama_get(path: str) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=8) as client:
            response = await client.get(f"{OLLAMA}{path}")
            response.raise_for_status()
            return response.json()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Cannot reach Ollama at {OLLAMA}. Start Ollama and retry. Details: {exc}",
        ) from exc


async def unload_model(model: str) -> None:
    """Ask Ollama to release this model after its benchmark block."""
    try:
        async with httpx.AsyncClient(timeout=45) as client:
            response = await client.post(
                f"{OLLAMA}/api/generate",
                json={
                    "model": model,
                    "prompt": "",
                    "stream": False,
                    "keep_alive": 0,
                },
            )
            response.raise_for_status()
    except Exception:
        # Best-effort unload: don't discard valid benchmark measurements.
        pass


async def run_model(
    model: str,
    prompt: str,
    temperature: float,
    num_predict: int,
    num_ctx: int = 2048,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
            "num_ctx": num_ctx,
        },
    }
    started = time.perf_counter()
    first_chunk_at: float | None = None
    chunks: list[str] = []
    final: dict[str, Any] = {}

    try:
        timeout = httpx.Timeout(300.0, connect=8.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST", f"{OLLAMA}/api/generate", json=payload
            ) as response:
                if response.status_code >= 400:
                    detail = (await response.aread()).decode(errors="ignore")
                    raise HTTPException(response.status_code, detail)

                async for line in response.aiter_lines():
                    if not line:
                        continue
                    item = json.loads(line)
                    piece = item.get("response", "")
                    if piece and first_chunk_at is None:
                        first_chunk_at = time.perf_counter()
                    chunks.append(piece)
                    if item.get("done"):
                        final = item
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Inference failed for {model}: {exc}"
        ) from exc

    ended = time.perf_counter()
    response_text = "".join(chunks)
    total_ms = (ended - started) * 1000
    ttft_ms = (
        (first_chunk_at - started) * 1000
        if first_chunk_at is not None
        else total_ms
    )
    eval_count = int(final.get("eval_count", 0) or 0)
    eval_duration_ns = int(final.get("eval_duration", 0) or 0)
    prompt_eval_count = int(final.get("prompt_eval_count", 0) or 0)

    tokens_per_second = (
        eval_count / (eval_duration_ns / 1_000_000_000)
        if eval_duration_ns > 0
        else 0.0
    )

    return {
        "model": model,
        "response": response_text,
        "ttft_ms": round(ttft_ms, 2),
        "total_ms": round(total_ms, 2),
        "tokens_per_second": round(tokens_per_second, 2),
        "prompt_eval_count": prompt_eval_count,
        "eval_count": eval_count,
        "load_duration_ms": round(
            int(final.get("load_duration", 0) or 0) / 1_000_000, 2
        ),
        "raw": final,
    }


def nvidia_snapshot() -> dict[str, Any] | None:
    """Return an instantaneous NVIDIA GPU snapshot when nvidia-smi is available."""
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        )
        parts = [part.strip() for part in completed.stdout.strip().splitlines()[0].split(",")]
        if len(parts) < 5:
            return None
        return {
            "name": parts[0],
            "utilization_percent": float(parts[1]),
            "memory_used_mb": float(parts[2]),
            "memory_total_mb": float(parts[3]),
            "temperature_c": float(parts[4]),
        }
    except Exception:
        return None


def hardware_snapshot() -> dict[str, Any]:
    memory = psutil.virtual_memory()
    return {
        "cpu_percent": psutil.cpu_percent(interval=None),
        "ram_used_percent": memory.percent,
        "ram_used_gb": round((memory.total - memory.available) / 1024**3, 2),
        "ram_available_gb": round(memory.available / 1024**3, 2),
        "gpu": nvidia_snapshot(),
    }


def rubric(response: str, checks: list[str]) -> dict[str, Any]:
    """Lexical/format heuristic only; this is not a factual-accuracy judge."""
    low = response.lower()
    coverage = sum(1 for check in checks if check.lower() in low) / max(len(checks), 1)
    has_content = min(len(response.strip()) / 220, 1.0)
    has_structure = bool(
        re.search(r"(^|\n)\s*(1[.)]|[-*•])", response)
        or "```" in response
        or len(response.splitlines()) >= 2
    )
    structure = 1.0 if has_structure else 0.65
    score = round((coverage * 0.55 + has_content * 0.25 + structure * 0.20) * 100, 1)
    return {
        "score": score,
        "coverage": round(coverage * 100, 1),
        "structure": round(structure * 100, 1),
        "length_sanity": round(has_content * 100, 1),
        "metric_type": "heuristic_quality_proxy",
        "disclaimer": "Heuristic proxy only; factual correctness is not verified.",
    }


@app.get("/api/health")
async def health():
    try:
        await ollama_get("/api/tags")
        return {"status": "online", "ollama": "connected", "ollama_host": OLLAMA}
    except HTTPException:
        return {
            "status": "offline",
            "ollama": "disconnected",
            "ollama_host": OLLAMA,
            "help": "Install/start Ollama, then retry.",
        }


@app.get("/api/system")
async def system():
    memory = psutil.virtual_memory()
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "logical_cores": psutil.cpu_count(),
        "ram_total_gb": round(memory.total / 1024**3, 2),
        "ram_available_gb": round(memory.available / 1024**3, 2),
        "ram_used_percent": memory.percent,
        "cpu_used_percent": psutil.cpu_percent(interval=0.2),
        "gpu": nvidia_snapshot(),
        "ollama_host": OLLAMA,
    }


@app.get("/api/ollama-processes")
async def ollama_processes():
    return await ollama_get("/api/ps")


@app.get("/api/models")
async def models():
    data = await ollama_get("/api/tags")
    return {
        "models": [
            {
                "name": model.get("name"),
                "size_bytes": model.get("size", 0),
                "size_gb": round(model.get("size", 0) / 1024**3, 2),
                "modified_at": model.get("modified_at"),
            }
            for model in data.get("models", [])
        ]
    }


@app.post("/api/chat")
async def chat(req: ChatRequest):
    result = await run_model(
        req.model, req.prompt, req.temperature, req.num_predict, num_ctx=2048
    )
    result["privacy_note"] = "Request processed by your local Ollama server."
    return result


@app.post("/api/benchmark")
async def benchmark(req: BenchmarkRequest):
    installed = {model["name"] for model in (await models())["models"]}
    missing = [model for model in req.models if model not in installed]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Models not installed: {', '.join(missing)}. Pull them with ollama pull MODEL.",
        )

    requested_models = list(dict.fromkeys(req.models))
    conn = db()
    experiment_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()
    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    attempted = {model: 0 for model in requested_models}
    successful = {model: 0 for model in requested_models}

    try:
        # Complete one model's trials, request unload, then move to the next.
        for model in requested_models:
            try:
                # One excluded warm-up per model.
                await run_model(
                    model,
                    "Reply with the single word ready.",
                    req.temperature,
                    16,
                    num_ctx=req.num_ctx,
                )

                for prompt_item in PROMPTS:
                    for repetition in range(1, req.repetitions + 1):
                        attempted[model] += 1
                        before = hardware_snapshot()
                        try:
                            result = await run_model(
                                model,
                                prompt_item["prompt"],
                                req.temperature,
                                req.num_predict,
                                num_ctx=req.num_ctx,
                            )
                            after = hardware_snapshot()
                            evaluation = rubric(result["response"], prompt_item["checks"])
                            row = {
                                "experiment_id": experiment_id,
                                "created_at": datetime.now(timezone.utc).isoformat(),
                                "model": model,
                                "prompt_id": prompt_item["id"],
                                "category": prompt_item["category"],
                                "repetition": repetition,
                                **result,
                                "evaluation": evaluation,
                                "hardware_before": before,
                                "hardware_after": after,
                            }
                            results.append(row)
                            successful[model] += 1

                            conn.execute(
                                """
                                INSERT INTO experiments VALUES (
                                    ?,?,?,?,?,?,?,?,?,?,?,?,?,?
                                )
                                """,
                                (
                                    str(uuid.uuid4()),
                                    row["created_at"],
                                    model,
                                    prompt_item["id"],
                                    repetition,
                                    result["response"],
                                    result["ttft_ms"],
                                    result["total_ms"],
                                    result["tokens_per_second"],
                                    evaluation["score"],
                                    result["prompt_eval_count"],
                                    result["eval_count"],
                                    result["load_duration_ms"],
                                    json.dumps(row),
                                ),
                            )
                            conn.commit()
                        except Exception as exc:
                            failures.append(
                                {
                                    "model": model,
                                    "prompt_id": prompt_item["id"],
                                    "repetition": repetition,
                                    "error": str(exc),
                                }
                            )
            except Exception as exc:
                failures.append(
                    {
                        "model": model,
                        "prompt_id": "warmup",
                        "repetition": 0,
                        "error": str(exc),
                    }
                )
            finally:
                await unload_model(model)

        summaries = []
        for model in requested_models:
            subset = [row for row in results if row["model"] == model]
            if not subset:
                continue
            summaries.append(
                {
                    "model": model,
                    "median_ttft_ms": round(
                        statistics.median(row["ttft_ms"] for row in subset), 2
                    ),
                    "median_total_ms": round(
                        statistics.median(row["total_ms"] for row in subset), 2
                    ),
                    "median_tokens_per_second": round(
                        statistics.median(row["tokens_per_second"] for row in subset), 2
                    ),
                    "mean_quality_proxy": round(
                        statistics.mean(row["evaluation"]["score"] for row in subset), 1
                    ),
                    "successful_runs": successful[model],
                    "attempted_runs": attempted[model],
                    "reliability_score": round(
                        successful[model] / attempted[model] * 100, 1
                    ) if attempted[model] else 0.0,
                    "runs": len(subset),
                }
            )

        max_speed = max(
            (item["median_tokens_per_second"] for item in summaries), default=0
        ) or 1.0
        for item in summaries:
            item["speed_score"] = round(
                item["median_tokens_per_second"] / max_speed * 100, 1
            )
            item["overall_score"] = round(
                0.40 * item["mean_quality_proxy"]
                + 0.30 * item["speed_score"]
                + 0.30 * item["reliability_score"],
                1,
            )

        summaries.sort(key=lambda item: item["overall_score"], reverse=True)

        return {
            "experiment_id": experiment_id,
            "created_at": created_at,
            "methodology": {
                "prompts": len(PROMPTS),
                "repetitions": req.repetitions,
                "warmup": "one excluded warm-up per model",
                "model_order": "sequential model blocks; unload requested after each model",
                "temperature": req.temperature,
                "num_predict": req.num_predict,
                "num_ctx": req.num_ctx,
                "quality": "heuristic lexical/format proxy; not verified accuracy or factuality",
                "hardware_metrics": (
                    "CPU/RAM/GPU snapshots before and after each run; "
                    "not per-run peak measurements"
                ),
                "overall_score": (
                    "40% heuristic quality proxy + 30% normalized median speed "
                    "+ 30% successful-run reliability; memory excluded"
                ),
            },
            "summaries": summaries,
            "failures": failures,
            "results": results,
        }
    finally:
        conn.close()


@app.get("/api/experiments")
async def experiments():
    conn = db()
    rows = conn.execute(
        """
        SELECT id, created_at, model, prompt_id, ttft_ms, total_ms,
               tokens_per_second, eval_score
        FROM experiments
        ORDER BY created_at DESC
        LIMIT 300
        """
    ).fetchall()
    conn.close()
    return {"records": [dict(row) for row in rows]}


@app.get("/api/experiments/{experiment_id}")
async def experiment_detail(experiment_id: str):
    conn = db()
    rows = conn.execute("SELECT raw_json FROM experiments ORDER BY created_at DESC").fetchall()
    conn.close()
    selected = []
    for row in rows:
        try:
            item = json.loads(row["raw_json"])
        except (TypeError, json.JSONDecodeError):
            continue
        if item.get("experiment_id") == experiment_id:
            selected.append(item)
    if not selected:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return {"experiment_id": experiment_id, "results": selected}


@app.get("/api/export.csv")
async def export_csv():
    conn = db()
    rows = conn.execute(
        """
        SELECT created_at, model, prompt_id, repetition, ttft_ms, total_ms,
               tokens_per_second, eval_score, prompt_eval_count, eval_count,
               load_ms, response
        FROM experiments
        ORDER BY created_at DESC
        """
    ).fetchall()
    conn.close()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "created_at", "model", "prompt_id", "repetition", "ttft_ms",
            "total_ms", "tokens_per_second", "quality_proxy", "prompt_tokens",
            "generated_tokens", "load_ms", "response",
        ]
    )
    writer.writerows([tuple(row) for row in rows])
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="airgap-benchmarks.csv"'},
    )
