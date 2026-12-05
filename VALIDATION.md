# 검증 기록

2026-12-05, Linux x86_64 작업 환경에서 확인했습니다.

- 고정된 llama.cpp `a105b192467c08611c1a00aec4f322bb947275ee`를 받아 bootstrap을 재실행해도 prefetch 수정이 유지되는 것을 확인.
- CMake Release + `GGML_NATIVE=OFF`로 C++ 엔진과 전체 CPU 추론 백엔드 컴파일 성공.
- `ctest --test-dir build --output-on-failure`: 1/1 통과 (미로드 상태 생성, 누락 모델, 잘못된 캐시 예산).
- `engine-test stories260K.gguf`: 실제 토큰 생성 및 문맥 초과 거부 통과. 테스트 모델 SHA-256: `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`.
- 프로젝트/Actions YAML 파싱, 쉘 스크립트 구문, Git diff 공백 검증 통과.

확인하지 못한 항목:

- 이 작업 환경에는 Xcode/iOS SDK/Swift 컴파일러가 없어 SwiftUI와 iOS 앱 빌드는 실행하지 못했습니다. GitHub Actions에 기기/시뮬레이터 빌드 작업을 구성했으나, 저장소 생성 API 권한이 없어 원격 빌드를 시작하지 못했습니다.
- Metal 전문가 캐시의 실기기 동작, Qwen4-35B-A3B 전체 GGUF 추론, 8GB iPad의 최대 메모리/속도/발열/SSD 호환성은 검증하지 않았습니다. 작은 CPU 모델의 성공은 이를 보장하지 않습니다.
- Apple 서명/기기 설치는 수행하지 않았습니다. 생성 IPA는 미서명입니다.
