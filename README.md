# FlashRT Pi0.5 서버 (openpi 호환)

> 원본 FlashRT 저장소: **<https://github.com/flashrt-project/FlashRT>**
>
> 이 저장소는 원본 FlashRT를 포크해, Jetson AGX Thor에서 Pi0.5(`pi05-pick_and_place_N_v1-fp-v2`)를
> openpi websocket 프로토콜로 서빙하도록 수정한 버전입니다. FlashRT 자체의 설명, 지원 모델과 벤치마크는
> 원본 저장소를 참고하세요.

서버(`serving/pi05_openpi_agent/`)는 openpi의 `WebsocketPolicyServer`와 같은 프로토콜을 씁니다.

## 1. 이미지 빌드 (최초 1회, 코드 변경 시)

```bash
docker build -f docker/Dockerfile.thor -t flashrt:dev --build-arg SOURCE_REVISION="$(git rev-parse HEAD)" --build-arg BUILD_JOBS=2 .
```

## 2. 컨테이너 실행

```bash
docker run --rm --gpus all --runtime=nvidia --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -p 8000:8000 \
  -it flashrt:dev
```

- `-p 8000:8000`: FlashRT 컨테이너 내부에서 8000번 포트로 서버를 오픈하며, 8000번 포트를 expose합니다.
- 기본적으로 checkpoint가 `/root/.cache/openpi/openpi-assets/checkpoints`에 있다고 가정합니다.

## 3. 서버 실행 (컨테이너 안)

```bash
cd /opt/FlashRT

# 최초 1회: 학습 데이터셋에서 캘리브레이션 프레임 16개 추출
#   → /root/.cache/flashrt_serving/calib_pick_and_place_N_v1.npz (이후 자동으로 사용됨)
python -m serving.pi05_openpi_agent.tools.make_calib_obs --num-frames 16

# 서버 기동 (기본값: fp8, action_horizon 50, fixed 프롬프트 모드, 0.0.0.0:8000)
python -m serving.pi05_openpi_agent.server
```

모델 로드, 캘리브레이션, 워밍업이 끝난 뒤에 포트가 열립니다(FP8 기준 약 9초, 캘리브레이션 프레임이 많으면 더 걸림).

### 정밀도 선택

```bash
python -m serving.pi05_openpi_agent.server --precision fp16   # fp16 | fp8(기본) | fp4 | fp4_full
```

### 주요 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--checkpoint` | `/root/.cache/openpi/openpi-assets/checkpoints/pi05-pick_and_place_N_v1-fp-v2` | openpi PyTorch 체크포인트 |
| `--asset-id` | `sm-park/pick_and_place_N_v1` | `<ckpt>/assets/<id>/norm_stats.json` |
| `--action-horizon` | `50` | 체크포인트에 `config.json`이 없어 명시 필요(FlashRT 기본값은 10) |
| `--precision` | `fp8` | `fp16` / `fp8` / `fp4` / `fp4_full` |
| `--state-prompt-mode` | `fixed` | `exact`는 프롬프트 길이가 바뀔 때마다 그래프를 다시 캡처(1~3 s 스파이크) |
| `--state-prompt-fixed-max-len` | `64` | 이 태스크의 프롬프트는 39~57 토큰 |
| `--calib-obs` | `/root/.cache/flashrt_serving/calib_pick_and_place_N_v1.npz` (없으면 동봉된 1프레임) | `.npz` 또는 `.pkl` |
| `--default-prompt` | `pick up the corn and place it on the plate` | 요청에 prompt가 없을 때 사용 |
| `--fa4` / `--no-fa4` | off | `fixed` 모드와 함께 쓸 수 없음 |
| `--host` / `--port` | `0.0.0.0` / `8000` | `-p 8000:8000`을 쓰려면 `0.0.0.0`에 bind해야 함 |

전체 옵션은 `python -m serving.pi05_openpi_agent.server --help`로 볼 수 있습니다.

## 4. 동작 확인 (로봇 없이)

서버가 떠 있는 상태에서 다른 셸로 컨테이너에 들어가 스모크 테스트를 돌립니다.

```bash
docker exec -it <container> bash
cd /opt/FlashRT
python -m serving.pi05_openpi_agent.tools.smoke_client --n 300
```

호스트에서 rollout이 쓰는 클라이언트 라이브러리로 확인하려면 openpi venv에서
`serving/pi05_openpi_agent/tools/smoke_client.py --use-openpi-client`를 실행합니다.

## 5. rollout 클라이언트 연결

호스트의 rollout은 기본값(`localhost:8000`)으로 그대로 접속합니다. 코드 수정은 필요 없습니다.

> ⚠️ rollout은 실제 로봇 팔을 움직입니다. 테스트 목적이라면 rollout 대신 위의 `smoke_client`를 쓰세요.

## 프로토콜 요약 (openpi와 동일)

- 연결 직후 서버가 metadata 프레임 1개를 보냄 (`action_horizon`, `cameras`, `precision` 등)
- 요청: msgpack-numpy `{"state": float[9] (deg), "images": {"cam_high": uint8[3,224,224], "cam_right_wrist": uint8[3,224,224]}, "prompt": str}`
- 응답: `{"actions": float32[50, 32], "policy_timing": {...}, "server_timing": {"infer_ms", "e2e_ms"}}`. 로봇은 `actions[:, :9]`만 사용
- 에러: traceback을 **text** 프레임으로 보낸 뒤 연결을 닫음(클라이언트는 예외를 내고 로봇을 hold). 서버는 새 연결을 계속 받음
