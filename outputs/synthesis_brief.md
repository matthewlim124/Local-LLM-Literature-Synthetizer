# Auditable Literature Synthesis

**Inclusion Criteria:** Empirical study with quantitative experimental results published in 2020 or later (exclude pure survey/review papers without original experiments).

## PRISMA Screening & Verification Summary (Deterministic)

- **Total Screened:** 21
- **Included:** 9 | **Excluded:** 12
- **Verified Grounded:** 9 | **Escalated (HITL):** 0
- **Verification Pass Rate:** 100.0% | **Self-Correction Retries:** 1

## Method & Dataset Trends

The literature synthesis identifies **9 verified empirical studies** (out of 21 screened) focusing on multimodal student engagement detection, with a strong emphasis on deep learning architectures and behavioral biometrics. The primary methodological approaches include:

- **Hybrid Architectures:** Combining Vision Transformers (ViT), Graph Attention Networks (GAT), and CNNs to fuse global facial features with relational landmark dependencies (e.g., 468 points).
- **Few-Shot & Meta-Learning:** Utilizing Prototypical Networks and supervised contrastive learning for low-data scenarios, specifically in SCB-05 datasets.
- **Stability-Centric Frameworks:** Employing class-aware losses, temporal augmentation, and heterogeneous ensembling to address class imbalance and improve reliability across multiple architectures.
- **Multi-Modal Fusion:** Integrating gaze direction, head pose, facial action units (AUs), and upper-body skeletal data (via MoveNet) alongside emotion recognition (FER 2013).

Dataset utilization is diverse but heavily reliant on established benchmarks:

- **Facial Expression:** DAiSEE (52 AUs, 68 landmarks) and FER 2013 are the most frequently cited datasets for expression-based engagement.
- **Pose & Behavior:** WACV2016 (1324 upper-body images) and custom balanced datasets are used for skeletal analysis.
- **Emerging Datasets:** SCB-05 and CMOSE (combining video, speech, and audio) represent newer contributions to the field with high-quality psychological annotations.

## Actionable Research Gaps & Contradictions (cite exact counts from the stats)

Analysis of the 9 included papers reveals specific contradictions regarding data provenance and temporal validity:

- **Temporal Validity:** While 2025 is the dominant publication year (**2** papers), there is significant uncertainty regarding future work. One paper claims a DOI indicating 2025, while another cites "Not specified in provided text (citation indicates 2026)" and a third explicitly states it was published in **March 2026**. This creates a contradiction where the dataset frequency lists "2026" as a valid year despite the current real-time being prior to that date.
- **Dataset Identification:** There is a notable gap in dataset specificity. While DAiSEE, FER 2013, and WACV are explicitly named, one study references "'the engagement dataset' without specific identification," and another uses "Not explicitly named" for its primary data source. This contrasts with the high specificity of others like CMOSE or SCB-05.
- **Methodological Overlap:** Multiple studies (3 out of 9) utilize DAiSEE, yet only one explicitly details the extraction of 52 action units and 68 landmarks in a combined GCN/CNN architecture, suggesting potential redundancy in feature engineering approaches across the field.

## Recommendations for Future Work

Based on the verified records, future research should prioritize:

1.  **Temporal Verification:** Establish clear publication dates for studies labeled

## PRISMA Exclusion Log

- `1801.07698v4.pdf`: The document is a LaTeX template file from the year 2015 (indicated by 'VOL. 14, NO. 8, AUGUST 2015'), which fails the inclusion criterion of being published in 2020 or later.
- `A Deep Visual Approach to Student Engagement Analysis Using Affective and Behavioral Cues.pdf`: The paper was accepted in October 2025, which is outside the specified inclusion window of '2020 or later' for final publication. Additionally, as a pre-print/accepted manuscript from a journal that typically publishes ahead-of-print content, it lacks the formal peer-reviewed status and stable DOI associated with a fully published article at the time of this screening.
- `A multimodal AI framework for real-time student engagement detection and adaptive feedback in higher education.pdf`: The paper was received in December 2025 and published online in March 2026. As this is a future publication relative to the current date, it cannot be accessed or verified as an empirical study with available quantitative results.
- `A systematic review of deep learning techniques for learners’ engagement prediction in electronic learning systems.pdf`: The paper is a 'systematic review' that summarizes existing literature rather than presenting original empirical experimental results. The inclusion criteria explicitly require studies with quantitative experimental results and excludes pure review papers.
- `A systematic review of multimodal emotion and sentiment analysis based agentic AI frameworks in educational systems.pdf`: The article is explicitly labeled as a **REVIEW** paper and its abstract states it adopts a 'PRISMA-based approach' to conduct a systematic review of existing publications. It does not present original empirical data or quantitative experimental results from new experiments conducted by the authors.
- `Affective computing in online higher education A systematic literature review.pdf`: The article is a 'systematic literature review' that analyzes existing studies published between 2019 and 2024. It does not present original empirical data or quantitative experimental results conducted by the authors themselves, which violates the inclusion criterion requiring an empirical study with original experiments.
- `Comparative Analysis of Deep Learning Architectures for Student Engagement Detection A Study on FER-2013 and DAiSEE Datasets.pdf`: The publication year cannot be confirmed as 2020 or later based on the provided text. The journal issue date is listed as 'June 2026', which indicates a future publication relative to the current real-time (2024/2025). Without an explicit publication year in the abstract confirming it was released in 2020 or later, this paper fails the temporal inclusion criterion.
- `DAiSEE.pdf`: The document header explicitly states 'VOL. 14, NO. 8, AUGUST 2015', which is prior to the required publication year of 2020. Additionally, the abstract describes the creation and introduction of a dataset (DAiSEE) rather than presenting new empirical experimental results on existing methods.
- `Emotional artificial intelligence in higher education A systematic review.pdf`: The article is explicitly titled as a 'systematic review' and its abstract states it conducts a 'configurative systematic review,' which does not meet the inclusion criterion of being an empirical study with quantitative experimental results.
- `FFDB feature fusion with debiased 3D landmark encoding and micro-expression augmentation for multimodal emotion recognition in e-learnin.pdf`: The publication date is listed as June 4, 2026. Since the current date is prior to this future date, the paper has not yet been published and does not meet the inclusion criterion of being 'published in 2020 or later'.
- `Neural network-based dynamic adaptation and multimodal fusion for class-imbalanced educational data processing A systematic review.pdf`: The paper is explicitly identified as a 'Survey paper' and its abstract states it 'comprehensively synthesizes 98 core empirical studies,' meaning it does not present original quantitative experimental results. It fails the inclusion criterion requiring an empirical study with new experiments.
- `The PRISMA 2020 statement an updated guideline for reporting.pdf`: This is a guideline paper describing the methodology for conducting and reporting systematic reviews, not an empirical study with quantitative experimental results. It does not contain original data or experimental findings.
