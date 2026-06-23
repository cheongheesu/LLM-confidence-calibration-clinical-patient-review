# LLM-confidence-calibration-clinical-patient-review
의료 리뷰 텍스트 데이터에서의 LLM 신뢰도 보정 방법론에 대한 고찰

# abstract
Recent large language models (LLMs) have been widely adopted across various domains. However, overconfidence and hallucination phenomena make it difficult for users to assess the reliability of generated information, limiting their applicability to real-world decision-making.
This study applies QA-calibration to a medical review dataset, examining whether each component significantly reduces calibration error (QACE). QA-calibration partitions data based on the contextual similarity of question–answer pairs and sequentially applies hierarchical scaling and histogram binning, with its complete configuration referred to as HS-QAB.
Experimental results show that histogram binning is the most effective component, while partition splitting and scaling show marginal effects, as LLM-elicited confidence scores are concentrated in a narrow range, limiting inter-partition calibration discrepancies.
The primary contribution is identifying conditions for applying HS-QAB to small-scale datasets with biased confidence distributions. Relaxing the error guarantee level from the original paper enables full application of HS-QAB. While QACE decreased after calibration, no notable improvement was observed in the selective answering metric (AUAC), suggesting that QACE reduction does not necessarily lead to AUAC improvement in low-discriminability settings. Further research is needed before calibrated confidence scores can be utilized in clinical decision-making.
