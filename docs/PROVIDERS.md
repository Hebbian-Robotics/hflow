# Add native-video providers to HFlow

For models that accept images, use [JPEG frames with your own VLM client](./PORTING.md#dialect-3-jpeg-frames-and-your-own-vlm-client).
If a server accepts video directly, package its request format as a provider.
Your pipeline still owns the HTTP client, authentication, retries and
interpretation of the answer.

## The contract

Implement [`NativeVideoProvider`](../src/hflow/providers.py). Give the
provider a registry `name` and a wire `protocol`. Its `prepare_video_request`
method builds a JSON-serializable body for one video and prompt. Type-check
your package against the protocol because runtime discovery checks only
that the members exist.

## What a provider package looks like

A minimal package (`hflow-vllm-video`, say) is one class and one entry point.

`src/hflow_vllm_video/provider.py`:

```python
import base64
from pathlib import Path


class VllmVideoProvider:
    """Builds chat-completions payloads with vLLM's video_url content part."""

    name = "vllm"
    protocol = "vllm-video"

    def __init__(self, model: str = "Qwen/Qwen2.5-VL-7B-Instruct") -> None:
        self.model = model

    def prepare_video_request(self, video_path: Path, prompt: str) -> dict[str, object]:
        video_b64 = base64.b64encode(video_path.read_bytes()).decode()
        return {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "video_url",
                            "video_url": {"url": f"data:video/mp4;base64,{video_b64}"},
                        },
                    ],
                }
            ],
        }
```

`pyproject.toml`:

```toml
[project.entry-points."hflow.video_providers"]
vllm = "hflow_vllm_video.provider:VllmVideoProvider"
```

The entry point may reference a provider **class** (discovery instantiates it with no arguments) or an already-constructed module-level **instance**. Keep the entry-point name equal to the provider's `name`: discovery registers under `provider.name` and warns when the two drift.

## Using a provider in a check

Install the provider in the pipeline environment. This check sends the
`wrist_cam` video to `MODEL_BASE_URL`. Only use an endpoint permitted to
receive the recording.

```python
import asyncio
import os

import httpx2

import hflow
from hflow.asyncio_utils import run_blocking
from hflow.providers import discover_providers

app = hflow.App("grasp-evaluation")


@app.check(version="1", requires=("vision-model",))
async def grasp_succeeded(episode: hflow.Episode) -> hflow.CheckResult:
    provider = (await run_blocking(discover_providers))["vllm"]
    payload = await run_blocking(
        provider.prepare_video_request,
        await run_blocking(episode.video, "wrist_cam"),
        "Did the gripper grasp the towel? yes/no",
    )
    endpoint = os.environ.get("MODEL_BASE_URL", "http://localhost:8000/v1")
    async with asyncio.timeout(60), httpx2.AsyncClient() as client:
        response = await client.post(f"{endpoint}/chat/completions", json=payload)
        response.raise_for_status()
    answer = response.json()["choices"][0]["message"]["content"]
    match answer.strip().lower():
        case "yes":
            succeeded = True
        case "no":
            succeeded = False
        case _:
            return hflow.CheckResult(measurements={"raw_answer": answer})
    return hflow.CheckResult(measurements={"grasp_succeeded": succeeded})
```

`discover_providers()` skips import errors, failing constructors and
missing protocol members with a warning. When two providers share a
name, discovery keeps the first and logs the conflict.

## Stability of the entry-point group

The entry-point group `hflow.video_providers` is part of the packaging
contract. A rename would require a documented breaking change.
