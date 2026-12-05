# 검증 기록

2026-12-05, Linux x86_64 작업 환경과 GitHub Actions에서 확인했습니다.

- 고정된 llama.cpp `a105b192467c08611c1a00aec4f322bb947275ee`를 받아 bootstrap을 재실행해도 prefetch 수정이 유지되는 것을 확인.
- CMake Release + `GGML_NATIVE=OFF`로 C++ 엔진과 전체 CPU 추론 백엔드 컴파일 성공.
- `ctest --test-dir build --output-on-failure`: 1/1 통과 (미로드 상태 생성, 누락 모델, 잘못된 캐시 예산).
- `engine-test stories260K.gguf`: 실제 토큰 생성 및 문맥 초과 거부 통과. 테스트 모델 SHA-256: `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`.
- 소형 모델을 실제 GGUF 두 조각으로 나눠 단일/분할 모델의 생성 텍스트 일치를 확인했습니다. 첫 조각 이외 선택, 조각 누락, 잘못된 조각 번호, 잘못된 split.count 타입 거부도 통과했습니다.
- 소형 모델에서 출력 제한 없이 600개 토큰 조각을 생성하며 256토큰 문맥을 8회 재계산했습니다. 콜백 중지, 취소, 유한 출력 제한, 음수 제한 거부도 통과했습니다.
- 프로젝트/Actions YAML 파싱, 쉘 스크립트 구문, Git diff 공백 검증 통과.

GitHub Actions 검증:

- [최초 원격 빌드](https://github.com/jsuooo/iPadMoE/actions/runs/47483925510)에서 iOS 기기 Release 앱, iOS 시뮬레이터 Debug 앱, Linux 엔진 테스트가 모두 통과했습니다.
- 후속 패키징 수정으로 동적 `llama.framework`를 앱에 포함하고, CI에서 포함 여부를 검사합니다. 최신 결과와 IPA는 저장소 Actions에서 확인할 수 있습니다.

확인하지 못한 항목:

- 터치·복사 중 생성 유지 수정은 코드 검토와 iOS 컴파일로 확인하며, 실제 iPad에서의 터치 회귀 검증은 수행하지 않았습니다. ANE/NPU 추론 경로는 구현하지 않았습니다.

- Metal 전문가 캐시의 실기기 동작, Qwen4-35B-A3B 전체 GGUF 추론, 8GB iPad의 최대 메모리/속도/발열/SSD 호환성은 검증하지 않았습니다. 작은 CPU 모델의 성공은 이를 보장하지 않습니다.
- Apple 서명/기기 설치는 수행하지 않았습니다. 생성 IPA는 미서명입니다.
