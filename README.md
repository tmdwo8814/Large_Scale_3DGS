# Large Scale 3DGS

MatrixCity 항공 영상 6장으로 DA3-GIANT-1.1이 생성한 Gaussian을 선택적으로 보정합니다. 정답 시점 1장에서 비교합니다. 데이터 분할과 실험 조건은 [PROTOCOL.md](PROTOCOL.md)에 있습니다.

- Python 3.11, Linux, RTX 6000 Ada, PyTorch 2.5.1 cu121을 기준으로 합니다.
- `MATRIXCITY_ROOT`는 `big_city/`가 들어 있는 MatrixCity 디렉터리입니다. `RA_CACHE`와 `RA_OUTPUT`은 캐시와 실험 결과 위치입니다.
- `scripts/install_server.sh`는 활성화된 환경에 의존성을 설치합니다. `scripts/prepare.py`는 데이터와 모델을 받습니다.
- 전체 캐시가 준비되면 `sbatch slurm/run.sh train_eval`로 학습과 표 1·2의 화질 평가를 한 번에 실행합니다. 기본 GPU 수는 4장입니다.

데이터, 모델 가중치, 실험 결과는 저장소에서 제외합니다. [MatrixCity](https://huggingface.co/datasets/BoDai/MatrixCity)와 [DA3-GIANT-1.1](https://huggingface.co/depth-anything/DA3-GIANT-1.1)의 이용 조건을 확인하세요.
