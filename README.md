# LLM-confidence-calibration-clinical-patient-review
의료 리뷰 텍스트 데이터에서의 LLM 신뢰도 보정 방법론에 대한 고찰

# abstract
Recent large language models (LLMs) have been widely adopted across various domains. However, overconfidence and hallucination phenomena make it difficult for users to assess the reliability of generated information, limiting their applicability to real-world decision-making.
This study applies QA-calibration to a medical review dataset, examining whether each component significantly reduces calibration error (QACE). QA-calibration partitions data based on the contextual similarity of question–answer pairs and sequentially applies hierarchical scaling and histogram binning, with its complete configuration referred to as HS-QAB.
Experimental results show that histogram binning is the most effective component, while partition splitting and scaling show marginal effects, as LLM-elicited confidence scores are concentrated in a narrow range, limiting inter-partition calibration discrepancies.
The primary contribution is identifying conditions for applying HS-QAB to small-scale datasets with biased confidence distributions. Relaxing the error guarantee level from the original paper enables full application of HS-QAB. While QACE decreased after calibration, no notable improvement was observed in the selective answering metric (AUAC), suggesting that QACE reduction does not necessarily lead to AUAC improvement in low-discriminability settings. Further research is needed before calibrated confidence scores can be utilized in clinical decision-making.

## 논문 제안 방법론
## HS-QAB (Hierarchical Scaling Question Answer histogram Binning )
### 계층적 스케일링과 히스토그램 비닝을 통해 신뢰도를 최대한 정답률과 가깝도록 변환한 후에 오차를 계산하도록 함. 이에 따라, 신뢰도가 정답률을 반영하여 최대한 보정 오차를 줄이고자 함이 목표임.
다른 기존 사후보정 방법론 : B (UMD, uniform-mass double-dipping histogram binning) , S (Platt Scaling ) 
본 연구에서는 각 방법론마다 QACE 값을 통한 paired t-test 검정을 통해 유의성을 확인 진행. 
실제 데이터에서의 적용 결과를 본 후, 비교 분석하여 최종적으로 유의 여부를 판단함.
