# Large Scale 3DGS

MatrixCity 항공 영상 6장으로 DA3-GIANT-1.1이 생성한 Gaussian을 선택적으로 보정합니다. 정답 시점 1장에서 비교합니다. 데이터 분할과 실험 조건은 [PROTOCOL.md](PROTOCOL.md)에 있습니다.

- Python 3.11, Linux, RTX 6000 Ada, PyTorch 2.5.1 cu121을 기준으로 합니다.
- `MATRIXCITY_ROOT`는 `big_city/`가 들어 있는 MatrixCity 디렉터리입니다. `RA_CACHE`와 `RA_OUTPUT`은 캐시와 실험 결과 위치입니다.
- `scripts/install_server.sh`는 활성화된 환경에 의존성을 설치합니다. `scripts/prepare.py`는 데이터와 모델을 받습니다.
- `scripts/check_gpu.py`와 `scripts/smoke.py --gpu`로 렌더링을 확인한 후 `scripts/run.py`의 `cache`, `train`, `evaluate`, `benchmark`를 순서대로 사용합니다.
- Slurm 예시는 [slurm/run.sh](slurm/run.sh)에 있습니다. 캐시·학습·평가는 기본 4장이고 지연 시간은 1장에서 측정합니다.

데이터, 모델 가중치, 실험 결과는 저장소에서 제외합니다. [MatrixCity](https://huggingface.co/datasets/BoDai/MatrixCity)와 [DA3-GIANT-1.1](https://huggingface.co/depth-anything/DA3-GIANT-1.1)의 이용 조건을 확인하세요.
