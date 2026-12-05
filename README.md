# iPad MoE

8GB iPad를 위한 **실험적** SwiftUI 로컬 GGUF 실행기. Qwen4-35B-A3B를 목표로 하며, llama.cpp의 Qwen4 변환/추론 및 전문가 교체 캐시 구현을 고정된 커밋으로 사용합니다. 텍스트 입력만 지원합니다.

> iOS 빌드 성공은 Qwen4가 8GB iPad에서 실행된다는 보장이 아닙니다. 이 저장소에서 Qwen4 실가중치/실기기 속도 검증은 수행하지 않았습니다. 활성 파라미터 3B는 전체 모델 저장 크기나 최대 RAM 사용량을 뜻하지 않습니다.

## 저장장치와 RAM 정책

- 모든 원본 텐서(전문가, attention, embedding 등)는 `MMAP` + CPU 버퍼로 열어 둡니다. 앱은 파일을 앱 저장소로 복사하지 않습니다.
- 전체 모델 사전 읽기(prefetch)는 껐습니다. Qwen4 n-gram 테이블은 `LLAMA_LAZY_MODE_ON`으로 필요한 행을 읽습니다.
- 계산 레이어는 Metal에 할당하고 `moe_cache_size`로 **선택된 전문가만** 통합 RAM의 Metal 캐시에 유지합니다. llama.cpp가 사용 빈도와 최근 사용을 기준으로 교체합니다. 누락된 전문가는 파일 매핑에서 읽어 캐시로 전달됩니다.
- 기본 캐시는 **512MiB**, 문맥 **1024**, batch/ubatch **32**입니다. 캐시 선택: 256/512/1024/1536MiB. CPU 진단 모드는 GPU 캐시를 사용하지 않습니다.
- 공통 가중치를 SSD에 둬도 계산할 때 RAM으로 읽어야 합니다. CPU 파일 캐시, 공통 연산의 GPU 전송, 중간 텐서, KV/순환 상태, 로짓 버퍼는 별도로 RAM을 씁니다. **설정한 캐시는 앱 전체 RAM 상한이 아닙니다.** iPadOS가 파일 페이지를 얼마나 회수하는지는 앱이 보장할 수 없습니다. SSD만 쓰고 RAM을 전혀 쓰지 않는 비전문가 영역은 구현할 수 없습니다.
- 전문가 전체는 4비트여도 대략 16GB 규모이므로 8GB RAM에 상주할 수 없습니다. 모든 전문가를 RAM에 넣는 대신 필요한 전문가를 교체합니다. 속도는 저장장치, 모델 양자화, 캐시 적중률, 발열에 크게 좌우됩니다.
- 모델 해제로 메모리를 반환할 수 있습니다. 화면 비활성화/메모리 경고 시 취소를 요청합니다. 진행 중인 Metal 명령은 즉시 중단되지 않을 수 있습니다.

## GitHub에서 빌드

1. 저장소의 **Actions → Build iPad app → Run workflow**를 실행합니다. `main` push도 자동 실행합니다.
2. 완료 후 `iPadMoE-unsigned` artifact를 받습니다. 압축 안에 `iPadMoE-unsigned.ipa`가 있습니다.
3. 이는 **미서명 IPA**입니다. 그대로 iPad에 설치할 수 없습니다. 본인의 Apple 서명/프로비저닝 환경으로 다시 서명해 설치하거나, Mac Xcode에서 프로젝트를 열고 Apple 계정/Team과 고유 Bundle ID를 설정하여 실제 iPad로 실행하세요. App Store/TestFlight 배포는 별도 유료 개발자 계정과 서명이 필요합니다. 본 저장소는 서명 인증서를 저장하지 않습니다.

빌드 머신은 `macos-15`이며 Xcode, Metal, Accelerate를 사용합니다. CI는 기기 앱 및 시뮬레이터 앱을 컴파일하고 Linux에서 엔진 오류 경로와 SHA-256으로 검증한 260K 소형 모델의 실제 토큰 생성, 단일/분할 출력 일치, 조각 누락·메타데이터 불일치 처리를 확인합니다. macOS에서는 폴더 검색과 첫 조각 필터도 검사합니다. 큰 모델 다운로드나 실기기 성능 테스트는 CI에서 실행하지 않습니다.

## Mac 로컬 빌드

```bash
brew install cmake xcodegen
./scripts/build-ios.sh
open iPadMoE.xcodeproj
```

Xcode에서 Team을 선택합니다. `increased-memory-limit`, `extended-virtual-addressing` entitlement는 지원되는 기기/프로비저닝에서만 효과가 있으며 8GB를 모두 앱에 할당한다는 의미가 아닙니다. 서명 도구가 지원하지 않으면 해당 권한 제거 후 작은 모델로 테스트하세요. 시뮬레이터는 실제 iPad RAM/성능 검증을 대신하지 않습니다.

## Qwen4 모델 준비

공식 모델: https://huggingface.co/Qwen/Qwen4-35B-A3B

공식 카드 기준: 35B/활성 3B + n-gram 약 20B + MTP 약 2B. 약 57B 전체 모델의 순수 4비트 데이터만 약 28.5GB이며 메타데이터/양자화 오버헤드는 추가됩니다. 다운로드/변환/병합에는 더 큰 여유 공간이 필요합니다. 8GB 기기에서는 작은 모델로 먼저 검증하고, Qwen4는 낮은 비트 양자화를 실험해야 합니다. 품질 저하와 미지원 연산 가능성이 있습니다. 모델 파일은 앱이나 빌드 artifact에 포함하지 않습니다.

- 이 저장소가 고정한 llama.cpp는 `Qwen4MoeForConditionalGeneration` 등을 `qwen4exp` GGUF 아키텍처로 변환합니다. 이름을 Qwen3.5로 바꾸거나 메타데이터를 속여 로드하지 마세요.
- 호환되는 **단일 또는 표준 분할 GGUF**를 준비하세요. `.safetensors`/FP8 원본을 앱에서 직접 읽거나 양자화하지 않습니다. 분할 GGUF는 병합 없이 엽니다. 모든 조각을 같은 폴더에 두고 파일명(`model-00001-of-000NN.gguf` 등)을 유지하세요. 앱의 **분할 GGUF 폴더** 버튼으로 해당 폴더를 선택하면 첫 조각을 자동으로 찾습니다. 여러 모델이 있으면 목록에서 고릅니다. 조각 누락·번호/개수 불일치는 로드 전에 오류로 표시합니다. 폴더 바로 아래의 GGUF만 검색하며 하위 폴더는 재귀 검색하지 않습니다. 임의로 이름을 바꾸거나 바이트 단위로 자른 파일은 지원하지 않습니다.
- 직접 변환하려면 충분한 RAM/SSD를 갖춘 컴퓨터에서 고정된 llama.cpp의 `convert_hf_to_gguf.py`, `llama-quantize`를 사용하세요. 일부 텐서가 저비트 양자화를 지원하지 않을 수 있으므로 변환 로그와 결과를 검증하세요. 본 프로젝트는 변환 성공을 가정하지 않습니다.
- 단일 파일은 **단일 GGUF**, 분할 모델은 **분할 GGUF 폴더**로 선택합니다. 분할 모델을 파일 하나로 선택하면 iPadOS가 다른 조각 접근을 거부할 수 있으므로 폴더를 선택하세요. 외장 SSD의 파일도 열 수 있지만 iPadOS/파일 제공자가 실제 로컬 파일 접근을 제공해야 합니다. iCloud 자리표시자는 먼저 다운로드하고, 외장 SSD는 모델 해제 전까지 분리하지 마세요. 재실행 후 파일을 다시 선택합니다.
- 첫 테스트는 출력 64토큰, 문맥 512, 캐시 256~512MiB로 하세요. 실행 실패 시 Xcode 기기 로그와 메모리 사용량을 확인하세요. 반복 실패는 해당 모델이 기기의 실용 메모리 한도를 넘는 신호일 수 있습니다.

프롬프트는 내장 GGUF chat template로 포맷합니다. 지원하지 않는 템플릿은 오류를 표시합니다. 각 요청은 별도 대화이며 기존 응답을 다음 요청에 자동 포함하지 않습니다. temperature 설정은 없고 재현 가능한 greedy sampling을 사용합니다. 채팅 기록/모델을 네트워크로 전송하는 기능은 없습니다.

## Linux 엔진 검증

```bash
./scripts/bootstrap.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF
cmake --build build --target engine-test -j 4
ctest --test-dir build --output-on-failure
# 선택: 작은 호환 GGUF로 실제 토큰 생성과 문맥 초과 처리를 검사
./build/engine-test /path/to/small.gguf
```

핵심 파일: `Engine/MoEEngine.cpp`(메모리 정책/추론), `App/Runner.swift`(직렬 작업/취소/파일 권한), `scripts/bootstrap.sh`(백엔드 고정), `.github/workflows/build.yml`(GitHub 빌드).

## 라이선스

앱 코드는 MIT. llama.cpp 및 GGML은 각 upstream 라이선스를 따릅니다. 모델은 별도 모델 라이선스를 확인하세요.
