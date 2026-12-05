# 연산 장치 지원 범위

현재 앱은 GGUF/llama.cpp의 Metal GPU와 CPU 경로를 사용합니다. **Apple Neural Engine(NPU/ANE)과 GPU의 동시 추론은 구현하지 않았습니다.**

- 고정된 llama.cpp `a105b192467c08611c1a00aec4f322bb947275ee`에는 ANE/Core ML 백엔드가 없습니다. 빌드는 Metal과 Accelerate를 포함합니다.
- 캐시를 256MiB 이상으로 설정하면 레이어를 GPU에 배정하고 전문가 GPU 캐시, 연산/KV offload를 활성화합니다. CPU 진단 모드는 이를 끕니다. 화면의 연산 장치는 불러온 컨텍스트의 구성 정보이며 GPU/NPU 사용률 측정값이 아닙니다. CPU 폴백은 유지합니다.
- Core ML의 `MLComputeUnits.all`은 Core ML 모델에 대해 OS가 사용할 수 있는 장치를 허용하는 설정입니다. GGUF를 ANE로 보내거나 GPU와 ANE의 실제 동시 실행을 보장하는 스위치가 아닙니다.
- 별도의 실험적 ANE 구현은 있지만, 이 앱의 Qwen4-35B-A3B, 저비트 MoE, n-gram 파일 매핑, 분할 GGUF, 전문가 캐시를 그대로 지원하는 iPad 백엔드로 검증되지 않았습니다. 해당 코드를 넣고 NPU 지원이라고 표시하지 않았습니다.
- 이 모델의 ANE 경로를 추가하려면 지원 연산과 양자화 형식의 변환/컴파일, GPU/ANE 간 스케줄링과 데이터 교환, 실제 iPad에서 출력 일치·최대 메모리·성능·하드웨어 실행 추적 검증이 필요합니다. GitHub의 컴파일 성공만으로 NPU 실행을 확인할 수 없습니다.

확인 자료(2026-12-05):

- [Apple MLComputeUnits](https://developer.apple.com/documentation/coreml/mlcomputeunits)
- [llama.cpp ANE 백엔드 논의](https://github.com/ggml-org/llama.cpp/issues/10453)
- [ggml-ane 실험 구현](https://github.com/arozanov/ggml-ane): private CoreML API, MUL_MAT 및 큰 prefill 행렬 중심

# 터치 시 중지 문제 수정

- Form의 기본 automatic 버튼 동작이 여러 버튼을 포함한 행 전체의 터치를 처리하지 않도록 기본 버튼 스타일을 명시했습니다. 실행·중지는 각각 명시적인 bordered 스타일을 사용합니다.
- 일시적 `.inactive` 전환에서는 취소하지 않습니다. 실제 `.background` 전환에서만 취소합니다. 스크롤, 응답 선택, 복사, 다른 빈 영역 터치는 취소 동작에 연결하지 않습니다.
- 생성 중 자동 화면 꺼짐을 막고 작업이 끝나면 원래 동작으로 돌립니다.
- 사용자 중지, 백그라운드 이동, iPadOS 메모리 부족 경고를 상태에서 구분합니다. EOS, 명시한 출력 제한, 실제 추론 오류도 기존처럼 생성을 끝낼 수 있습니다.
- 실제 iPad 터치 회귀 검증은 아직 수행하지 않았습니다. 기기에서 생성 중 빈 행 영역/응답 스크롤/코드 복사를 각각 사용해 계속 생성되는지 확인하고, 중지 버튼으로 정상 취소되는지 확인해야 합니다.
