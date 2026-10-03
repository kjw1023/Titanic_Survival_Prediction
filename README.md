# Titanic Survival Prediction

**작성자:** 김정우 &nbsp;&nbsp;|&nbsp;&nbsp; **작성일:** 2026-09-23

---

## 📋 요약 (Executive Summary)

- **데이터셋:** [Kaggle Titanic Competition](https://www.kaggle.com/competitions/titanic/data)
- **데이터:** Titanic Survival Predictions (Kaggle)
- **규모:** 1,309 관측치 × 11 변수 (중복 제거 후)
- **문제 유형:** 이진 분류 (생존/사망 예측)
- **종속변수:** `Survived` (0=사망, 1=생존)
- **최종 설명변수:** 7개 (Title, Pclass, Age, Fare, FamilySize, Embarked, HasCabin)

> 타이타닉 탑승객의 신분, 객실 등급, 요금, 나이, 가족 규모를 이용해 생존 여부를 **F1 = 0.8085, ROC_AUC = 0.9116의 성능으로 예측**했습니다. **RandomForest 모델**이 교차검증(5-Fold) 기준 최고 성능(F1 = 0.8168)을 보였으며, 과적합 진단에서 일반화 능력도 우수했습니다.

---

## 📁 폴더 구조

```
Titanic_Survival_Prediction/
├── 1. 프로젝트 개요.ipynb                    # 데이터 구조·품질 점검, 파생변수 생성
├── 2. 탐색적 데이터 분석(EDA).ipynb         # 단변량·이변량·다변량 분석, 변수 선택
├── 3. 모델링.ipynb                         # 베이스라인 모델 8종 구축
├── 4. 하이퍼파라미터 튜닝.ipynb             # GridSearchCV로 성능 최적화
├── 5. 과적합 진단.ipynb                     # 일반화 능력 평가, Feature Importance
├── 6. SHAP 분석.ipynb                      # 모델 해석, 변수별 기여도 시각화
│
├── titanic.csv                              # 원본 데이터셋
├── titanic_qtcheck.xlsx                     # 품질 점검 완료 데이터
├── titanic_categorical_summary.xlsx         # 명목형 변수 기술통계
├── titanic_numerical_summary.xlsx           # 연속형 변수 기술통계
├── titanic_features.xlsx                    # EDA 후 최종 변수셋
├── titanic_features_labelled.xlsx           # 라벨링 완료 데이터 (모델 입력)
│
├── titanic/
│   ├── baseline/                            # 베이스라인 모델 8종 (.pkl)
│   ├── tune/                                # 튜닝된 모델 8종 (.pkl)
│   └── importance/                          # 최종 모델 (RandomForest) 및 Feature Importance
└── README.md                                # 본 문서
```

---

## 🔍 분석 단계

### 1️⃣ **프로젝트 개요** ([1. 프로젝트 개요.ipynb](1.%20프로젝트%20개요.ipynb))
- **데이터 구조 점검:** 1,309행 × 12열 (PassengerId 포함)
- **결측치 분석:** Age 263건(20.1%), Cabin 1,014건(77.5%), Embarked 2건(0.15%)
- **파생변수 생성:**
  - `Title`: 이름에서 호칭 추출 (Mr/Mrs/Miss/Master/Officer 5종으로 통합)
  - `FamilySize`: SibSp + Parch + 1 (동승 가족 수)
  - `HasCabin`: Cabin 결측 여부를 변수화 (결측이 정보가 될 수 있음)
- **결측치 처리:** 호칭별 중앙값/최빈값으로 대체

### 2️⃣ **탐색적 데이터 분석** ([2. 탐색적 데이터 분석(EDA).ipynb](2.%20탐색적%20데이터%20분석\(EDA\).ipynb))

#### 단변량 분석
- **종속변수 분포:** 사망 815건(62.3%) vs 생존 494건(37.7%) → 약한 불균형
- **범주형 독립변수:**
  - `Title`: Mr 58.1% · Miss 20.2% · Mrs 15.4% (가장 작은 범주 Officer 1.8%)
  - `Pclass`: 3등급 54.2% · 1등급 24.7% · 2등급 21.2%
  - `HasCabin`: 기록 없음 77.5% · 기록 있음 22.5%
  
- **연속형 독립변수:**
  - `Age`: 왜도 +0.480 (호칭별 중앙값 대체의 흔적 5개 봉우리)
  - `Fare`: 왜도 +4.37 (극심한 오른쪽 꼬리)
  - `FamilySize`: 왜도 +2.85 (1명에 60.4% 집중)

#### 이변량 분석 (종속변수와의 관계)
| 변수 | 검정 | 유의확률 | 생존확률 분포 |
|---|---|---|---|
| `Title` | χ² | <0.001 | Mrs 87.1% · Miss 79.2% · Master 37.7% · Mr 10.8% |
| `Pclass` | χ² | <0.001 | 1등급 57.6% → 2등급 42.2% → 3등급 26.9% (단조 감소) |
| `Fare` | Mann-Whitney U | <0.001 | 사망 평균 23.87 < 생존 평균 48.81 (2배 차이) |
| `FamilySize` | Mann-Whitney U | <0.001 | 1명 29.2% → 4명 72.1% → 11명 18.2% (역U자) |
| `HasCabin` | χ² | <0.001 | 기록 있음 61.0% vs 없음 31.0% (약 2배) |
| `Age` | Mann-Whitney U | **0.129** | 사망 29.91세 vs 생존 28.63세 (단독으로는 무관) |

#### 다변량 분석 (변수간 관계)
- **`FamilySize`와 원재료의 높은 상관:**
  - FamilySize ↔ SibSp: **+0.848** (Strong)
  - FamilySize ↔ Parch: **+0.796** (Strong)
  - → 셋 중 하나만 선택 필요

#### 최종 변수 선택
| 채택 | 변수 | 선택 근거 | 효과크기 |
|---|---|---|---|
| ✅ | `Title` | χ² 638.38, **V = 0.698 (Strong)** / 성별·나이 정보 압축 / "여성과 어린이 먼저" 규칙 반영 |
| ✅ | `Pclass` | χ² 91.72, V = 0.265 / 1등급 57.6% → 3등급 26.9% 단조 감소 |
| ✅ | `Fare` | Mann-Whitney U p<0.001 / 생존자 평균 2배 |
| ✅ | `FamilySize` | Mann-Whitney U p<0.001 / SibSp·Parch 대체 (변수 2개→1개) |
| ✅ | `Age` | 보류 채택 / 단독 무관이나 억제효과 가능성 / 다른 변수 대체 불가 |
| ✅ | `Embarked` | χ² 24.19, V = 0.136 / C 49.3% · S 33.5% |
| ✅ | `HasCabin` | χ² 86.55, V = 0.257 / 기록 61.0% vs 미기록 31.0% |
| ❌ | `Sex` | `Title`에 포섭 (Mr/Master=남성, Miss/Mrs=여성) |
| ❌ | `SibSp`·`Parch` | `FamilySize`로 대체 |

---

## 💻 모델링 프로세스

### 3️⃣ **모델링 (베이스라인 구축)** ([3. 모델링.ipynb](3.%20모델링.ipynb))

8개 모델 계열 구축:

**선형 계열:**
- Logistic Regression
- Ridge Classifier
- Lasso (L1 규제)
- ElasticNet (L1+L2 규제)

**비선형 계열:**
- KNeighborsClassifier
- Support Vector Classifier (SVC)

**트리 계열:**
- DecisionTree

**앙상블:**
- RandomForest
- XGBoost
- LightGBM
- CatBoost

### 4️⃣ **하이퍼파라미터 튜닝** ([4. 하이퍼파라미터 튜닝.ipynb](4.%20하이퍼파라미터%20튜닝.ipynb))

각 모델에 대해 GridSearchCV(5-Fold CV)로 최적 파라미터 탐색:

주요 결과:

| 순위 | 모델 | F1 | ROC_AUC | Accuracy | CV 기준 |
|---|---|---|---|---|---|
| 1️⃣ | DecisionTree | 0.8128 | 0.8748 | 0.8664 | **0.8022** |
| 2️⃣ | **RandomForest** | 0.8085 | **0.9116** | 0.8626 | **0.8168** ⭐ |
| 3️⃣ | CatBoost | 0.8071 | 0.9107 | 0.8577 | 0.8118 |
| 4️⃣ | XGBoost | 0.8053 | 0.9033 | 0.8567 | 0.8062 |

### 5️⃣ **과적합 진단 & Feature Importance** ([5. 과적합 진단.ipynb](5.%20과적합%20진단.ipynb))

#### 과적합 판정
**RandomForest 채택 근거:**
- Train/CV/Test F1: 0.8355 / **0.8168** / 0.8085 → **Gap 1.87%** ✅
- 1위 DecisionTree와의 CV F1 차이: 0.0146 (5-Fold 표준편차 ±0.027 이내)
- **학습곡선:** 표본 170개만으로 이미 CV F1 0.81 도달, 이후 안정적 → 적은 데이터도 일반화 우수

#### Feature Importance (누적 비율 기준)
| 순위 | 변수 | 중요도 | 누적 | 해석 |
|---|---|---|---|---|
| 1 | `Title` | **67.3%** | 67.3% | 압도적 1위 / 2위 Fare(9.4%)의 **7배** |
| 2 | `Fare` | 9.4% | 76.7% | 요금 효과 |
| 3 | `Age` | 6.8% | 83.5% | 나이 미세 조정 |
| 4 | `Pclass` | 6.3% | 89.8% | 객실 등급 |
| 5 | `FamilySize` | 5.1% | 94.9% | 가족 규모 |
| 6 | `HasCabin` | 3.3% | 98.2% | 선실 기록 |
| 7 | `Embarked` | 1.8% | 100.0% | 탑승 항구 |

**해석:** 타이타닉의 생존은 사실상 **"당신은 성인 남성(Mr)인가 아닌가?"** 하나로 결정된다.

#### 변수 축소 모델 재평가
- 채택 변수 5개(Title, Fare, Age, Pclass, FamilySize)로 재학습
- 탈락 변수 2개(Embarked, HasCabin) 제외
- **결과:** CV F1 0.8168 → **0.8152** (0.16%p 하강, 표준편차 이내) ✅
- **선택:** 원본 7개 변수 유지 (성능 손실 없고 정보 손실도 작음)

---

## 📊 SHAP 분석 ([6. SHAP 분석.ipynb](6.%20SHAP%20분석.ipynb))

### Force Plot & Beeswarm

**기준선(Base value):** 0.3778 (정보 없을 때의 생존확률 37.78%)

#### 주요 발견

| 변수 | SHAP 효과 | 해석 |
|---|---|---|
| **`Title_2`(Mr)** | −0.10 ~ −0.19 | 성인 남성이면 생존확률 **13~19%p 감소** |
| **`Title_1`(Miss)** | +0.10 ~ +0.22 | 미혼 여성이면 생존확률 **10~22%p 증가** |
| **`Title_3`(Mrs)** | +0.20 ~ +0.26 | 기혼 여성이면 생존확률 **20~26%p 증가** (Miss보다 높음) |
| **`Fare`** | ±0.13 (연속) | 저가 → 고가로 갈수록 **단조 증가** / 50달러 이상은 효과 수렴 |
| **`Pclass_3`(3등급)** | −0.01 ~ −0.09 | 3등급이면 **1~9%p 감소** (Title 효과의 1/3) |
| **`FamilySize`** | −0.22 (최대) | **대가족(5명+)이 확률을 크게 낮춤** / 정상적 가족(1~4명)은 중립적 |
| **`Age`** | ±0.08 (약함) | 고령일수록 약하게 **감소 추세** |

### Dependence Plot (상호작용)

**`Title × Pclass` 상호작용 (진짜 상호작용):**
- 상등석(1·2등급): 여성·아동이 남성의 **2배 플러스** 효과
- 3등급: 여성·아동도 페널티를 받지만 남성보다 훨씬 큼
- **해석:** 남성은 어차피 낮아서 등급차가 별 의미 없음 / 여성·아동은 등급이 생사를 갈렸음

**`FamilySize의 임계효과 (Hockey-stick):**
- 1~4명: 평평함 (SHAP ≈ ±0.05)
- 5명 이상: 급락 (SHAP ≤ −0.15)
- **경계:** 4명과 5명 사이

---

## 🎯 핵심 결과 요약

| 항목 | 내용 |
|---|---|
| **최종 모델** | RandomForest (GridSearchCV 튜닝) |
| **테스트 성능** | F1 = 0.8085 · ROC_AUC = 0.9116 · Accuracy = 0.8626 |
| **교차검증 성능** | F1 = 0.8168 ± 0.027 (5-Fold) |
| **과적합 판정** | ✅ Good Fit (Train-CV Gap 1.87% < 임계값 15%) |
| **입력 변수** | 7개 (Title, Pclass, Embarked, HasCabin, Age, Fare, FamilySize) |
| **가장 중요한 변수** | `Title` (중요도 67.3%) |
| **예측 기준** | 주로 신분(67%) + 요금·등급(16%) + 나이·가족(11%) |

---

## 📈 모델 성능 비교

### 베이스라인 (튜닝 전)

| 모델 | F1 | ROC_AUC | Accuracy |
|---|---|---|---|
| Logistic | 0.7956 | 0.8562 | 0.8382 |
| Ridge | 0.7911 | 0.8516 | 0.8352 |
| KNN | 0.7982 | 0.8629 | 0.8442 |
| DecisionTree | **0.8083** | 0.8641 | 0.8532 |
| **RandomForest** | **0.8106** | **0.8852** | **0.8552** |
| XGBoost | 0.8076 | 0.8857 | 0.8547 |

### 튜닝 후 (최종)

| 모델 | F1 | ROC_AUC | Accuracy | CV F1 |
|---|---|---|---|---|
| DecisionTree | 0.8128 | 0.8748 | 0.8664 | 0.8022 |
| **RandomForest** | **0.8085** | **0.9116** | **0.8626** | **0.8168** ⭐ |
| CatBoost | 0.8071 | 0.9107 | 0.8577 | 0.8118 |

**RandomForest 최종 선택 이유:**
1. **CV 기준 최고 성능** (F1 = 0.8168)
2. **안정성 우수** (Train-CV Gap 최소)
3. **확률 품질 최고** (LogLoss = 0.350)
4. **일반화 능력 우수** (학습곡선 수렴)

---

## 🔧 기술 스택

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.0%2B-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-00BFFF?logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.0%2B-7CB342?logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2%2B-FFD700?logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-0.42%2B-FF6B6B?logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7%2B-11557C?logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-0.12%2B-4C72B0?logoColor=white)

---

## 📚 참고자료

### 데이터 출처
- **Kaggle:** https://www.kaggle.com/competitions/titanic/data
- **파일명:** `titanic.csv` (1,309행 × 12열)

### 라이브러리
- `helpers.py`: 커스텀 패키지 (데이터 품질 점검, 통계 분석, 시각화, 머신러닝)
- scikit-learn, XGBoost, LightGBM, CatBoost (모델, 하이퍼파라미터 튜닝)
- SHAP (모델 해석)

---

## 💡 회고

### 새로 익힌 기법
- **파생변수 엔지니어링:** 
  - 이름에서 호칭 추출(`Title`) → 원본 18종을 의미별로 5종 통합
  - 결측을 변수화(`HasCabin`) → 결측 77.5%가 정보가 됨을 확인
  - 가족 규모 합성(`FamilySize`) → 2개 변수를 1개로 대체하며 정보 손실 최소화

- **고수준의 이진분류 평가:**
  - 클래스 불균형 62:38 상황에서 정확도 62.3% 바닥값 인식
  - F1·재현율·정밀도·ROC_AUC를 함께 봐야 함을 체감
  - 교차검증(5-Fold)으로 한 번의 테스트셋 변동 구분

- **모델 선택의 정교함:**
  - 1위 DecisionTree vs 2위 RandomForest: Test 성능은 1위가 근소하게 앞섬
  - 그러나 **CV 성능·안정성·확률품질(LogLoss)을 함께 봤을 때 RF가 훨씬 우수**
  - "Test 1등"이 아니라 "CV 1등 + 실무 유용성"을 선택하는 경험

- **SHAP 분석의 해석:**
  - Bar Plot: 전역 변수 중요도
  - Beeswarm: 방향·크기·분포 (개별 영향도)
  - Dependence Plot: 변수간 상호작용 (더미변수의 함정 포함)
  - 같은 결론을 다른 방법(Feature Importance vs SHAP)이 도달했을 때의 신뢰성

### 주요 발견

1. **"여성과 어린이 먼저"가 데이터에 명시적으로 나타남**
   - Title 하나가 중요도 67% 독점
   - Mrs 87.1% → Mr 10.8% (약 8배)
   - Master 37.7% (남성 일반인 12.9%의 3배)

2. **효과크기는 작지만 효과는 실제인 변수들**
   - Embarked(1.8%), HasCabin(3.3%)은 Cramer's V가 "Weak"
   - 그러나 생존율 차이는 실질적 (HasCabin: 31% vs 61%)
   - 범주 불균형과 관계의 강도는 다름을 배움

3. **대가족의 임계효과**
   - FamilySize 1~4명: 중립적
   - FamilySize 5명↑: 급락 (생존확률 22.7~18.2%)
   - 혼자 보호받을 수 있던 범위의 한계

### 한계 및 다음 과제

- **데이터 한계:**
  - Age 20.1% 결측을 호칭별 중앙값으로 채움 → 5개 봉우리 생성
  - 해석 시 항상 "20.1%는 대체값"임을 염두
  
- **모델 개선 방향:**
  - 클래스 불균형(62:38)을 명시적으로 다루기 (SMOTE, 가중치 조정)
  - 앙상블 스윕(voting, stacking)으로 추가 성능 압축

- **해석 심화:**
  - SHAP의 Dependence Plot에서 더미변수의 배타성 구조 명확히 분리
  - Title·Pclass·Sex의 다중공선성을 VIF·공분산 행렬로 정량화
