# Active View 3DGS

학습된 3D Gaussian Splatting(3DGS) 모델과 후보 카메라 자세를 입력받아, 다음에 촬영할 위치를 추천합니다. 추가 촬영 장수 `K`를 지정하면 추천 순서에 따라 카메라 위치와 회전을 출력합니다.

## 시점 선택

1. **방향 점수**는 모델 중심에서 각 카메라를 향하는 방향을 비교합니다. 후보 방향이 기존 학습 카메라의 방향과 다를수록 점수가 높습니다. 모델 중심은 Gaussian 위치의 축별 중앙값으로 구합니다. [COVER](https://arxiv.org/html/2604.05259v1)
2. **색상 불확실성 점수**는 학습 카메라에서 기본 색상 계수(`SH DC`)가 픽셀 RGB에 얼마나 영향을 주는지 추정합니다. 관측이 약했던 색상 계수가 후보 화면에 크게 기여하면 점수가 높습니다. 고정된 모델에서 배경을 포함한 전체 화면을 평가합니다. [OUGS](https://arxiv.org/html/2511.09397v3)
3. **여러 시점 추천**은 방향 점수와 불확실성 순위 백분위를 같은 비중으로 합산합니다. 한 장을 고를 때마다 그 위치를 다음 방향 비교에 포함해, 비슷한 촬영 방향이 반복 선택되는 것을 줄입니다.

기존 3DGS의 PLY 로더, `MiniCam`, CUDA 렌더러를 재사용합니다. `evaluate_candidates.py`가 입력과 결과 저장을 담당하고, `utils/view_scoring.py`와 `utils/view_uncertainty.py`에서 점수를 계산합니다.

## 실행

재귀 클론으로 CUDA 렌더러 서브모듈을 함께 가져옵니다. 평가기를 Ubuntu와 CUDA 환경에서 검증했습니다. 3DGS 설치와 학습 방법은 [기존 3DGS README](https://github.com/cosmicdust3927/active-view-3dgs/blob/54c035f7834b564019656c3e3fcc3646292f727d/README.md)를 참고하세요.

```bash
git clone --recursive https://github.com/cosmicdust3927/active-view-3dgs.git
cd active-view-3dgs
conda env create --file environment.yml
conda activate gaussian_splatting
```

### 합성 장면으로 확인

아래 예제는 Gaussian 두 개와 카메라 자세를 생성하고 그중 두 시점을 추천합니다. 입력 사진과 사전 학습 모델 없이 CUDA 환경에서 실행할 수 있습니다.

```bash
python tests/make_candidate_fixture.py --output output/candidate_fixture
python evaluate_candidates.py \
  --config output/candidate_fixture/config.json \
  --output output/candidate_recommendations \
  --num-select 2
```

### 자신의 모델에 적용

[설정 예시](docs/candidate_config.example.json)를 복사해 모델과 카메라 경로를 수정합니다.

| 설정 | 입력 |
| --- | --- |
| `model_path` | `point_cloud/iteration_<N>/point_cloud.ply`가 들어 있는 모델 디렉터리 |
| `cameras_path` | 학습·후보 카메라가 들어 있는 3DGS `cameras.json`. 자세는 모델과 같은 월드 좌표계 사용 |
| `observed_ids` | 모델의 실제 학습 이미지 ID |
| `candidate_ids` | 추천 대상으로 평가할 후보 자세의 ID |
| `evaluation_ids` | 품질 비교에 남겨 둘 이미지 ID. 선택 항목 |
| `provenance` | 모델 학습 이력과 COLMAP 자세·초기 점군을 구하는 데 사용한 이미지 범위 |

카메라 ID는 `cameras.json`의 `img_name`과 일치해야 합니다. 후보 자세의 실제 RGB 사진은 평가기에 필요하지 않습니다. 상대 경로는 설정 파일이 있는 디렉터리를 기준으로 해석합니다. `sh_degree`는 PLY와 일치시킵니다.

```bash
python evaluate_candidates.py \
  --config path/to/config.json \
  --output output/view_recommendations \
  --num-select 3
```

출력 경로에는 실행할 때마다 새 디렉터리를 지정합니다.

- `recommended_poses.json`에 추천 순서, 카메라 중심 `position_world`(X, Y, Z), 3×3 `camera_to_world_rotation`을 저장합니다.
- `results.json`에 후보별 점수, 선택 순서, 제외 사유와 실행 설정을 저장합니다.

위치는 모델 월드 좌표계의 장면 단위입니다. 촬영 장비에 전달하려면 장치 좌표계로 변환해야 합니다. 현재 추천 범위는 입력으로 제공한 후보 자세입니다.

## Truck 실험

Tanks and Temples의 Truck에서 초기 사진 20장으로 학습한 모델을 기준으로 202개 후보 중 3개를 추천했습니다. 모델을 갱신할 때는 초기 PLY에서 Gaussian 파라미터를 불러오고 옵티마이저를 새로 시작했습니다. 두 갱신 모델의 학습량은 각각 1,000스텝입니다.

| 모델 | 별도 평가 29시점 평균 PSNR |
| --- | ---: |
| 초기 20장 모델 | 14.00 dB |
| 기존 20장만 추가 학습 | 14.05 dB |
| 기존 20장과 추천 3장으로 추가 학습 | 15.77 dB |

이 결과는 Truck 한 장면에서 얻었습니다. 평가 사진 29장은 3DGS 최적화에 사용하지 않았으며, 카메라 자세와 초기 점군은 전체 Truck 이미지의 COLMAP 결과를 사용했습니다.

## 출처 및 라이선스

GraphDeco–Inria의 3D Gaussian Splatting 구현을 기반으로 합니다. 원본 저자와 인용 정보, 사용 조건은 아래 문서를 참고하세요. [원본 프로젝트](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) · [라이선스](LICENSE.md)
