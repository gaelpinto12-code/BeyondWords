# Project examination and handover Q&A

Answers distinguish completed research from planned engineering. Numerical results are recorded project results, not independently reproduced in this export.

## Motivation and scope

**1. What problem are we solving?** Eight-class classification of expressed emotion from audio and facial video.

**2. Why two models?** Voice and face provide complementary cues; independent models allow separate evaluation and late fusion.

**3. Is it mind reading?** No. It estimates expression categories, not internal emotional state.

**4. Why the social motivation?** Some people find social cues difficult. The app is a research prototype, not a clinical or diagnostic tool.

**5. Why four seconds?** A fixed input simplifies preprocessing and model consistency. Longer inputs are future work.

**6. What is multiclass classification?** One mutually exclusive label selected from eight categories, not multilabel prediction.

## Dataset

**7. Why RAVDESS?** Paired labeled speech audio/video, multiple actors, controlled recordings and a published research basis.

**8. How many examples?** 1440 paired speech performances, 1440 WAV and 1440 MP4 files, not 2880 independent performances.

**9. How many actors?** 24, 60 speech examples each.

**10. Which labels?** Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, Surprised.

**11. Why fewer neutral examples?** Neutral has one intensity level; other categories have two. Neutral 96, others 192.

**12. How do filenames work?** Modality, vocal channel, emotion, intensity, statement, repetition, actor. Match audio and video on the six fields after modality.

**13. What does 03-01-05-02-01-01-12.wav mean?** Audio-only, speech, angry, strong intensity, first statement, first repetition, actor 12.

**14. Are labels genuine feelings?** No, actors were instructed to express emotions. Human evaluation supports dataset validity but not natural-world certainty.

**15. What biases matter?** English speech, fixed sentences, limited actors, controlled lighting/audio, acted expressions and class imbalance.

**16. Why split by actor?** Prevent identity leakage and test generalization to unfamiliar people.

**17. Can we use more datasets?** Proposal permits considering them; check compatibility, licenses and mentor approval for major changes.

## Preprocessing

**18. Why preprocess?** Standardize input shapes and scales and reduce irrelevant variation.

**19. Audio sampling rate?** 16 kHz; four seconds corresponds to 64000 samples.

**20. How handle short/long audio?** Pad or truncate to fixed length in research preprocessing; app validation remains planned.

**21. What is a waveform?** Amplitude versus time.

**22. What is a spectrogram?** Time-frequency energy representation.

**23. Why Mel?** A frequency scale approximating aspects of human pitch perception, providing a 2D input for CNNs.

**24. What are FFT and hop length?** FFT size controls frequency analysis window; hop is spacing between adjacent analysis frames. Used 1024 and 256.

**25. Why decibels?** Compress dynamic range using logarithmic scaling.

**26. Why normalization?** Consistent numerical scale. Audio dB values clipped after mapping [-80,0] to [0,1].

**27. Audio tensor shape?** (1,64,251) per example.

**28. Video preprocessing?** Eight frames from 20–80% of clip, fixed crop, grayscale, 96×96 resize, normalize.

**29. Is face detection used?** No, the research uses a fixed expected face region. This is a limitation.

**30. Why grayscale?** Reduce channels and color variation; it can also discard useful cues.

**31. Video tensor shape?** (8,1,96,96) per example.

**32. Does video CNN model motion explicitly?** No. It averages frame features; temporal order is not explicitly modeled.

## Neural networks and training

**33. What is supervised learning?** Learning from inputs paired with known labels.

**34. What is deep learning?** Learning representations through multiple neural-network layers.

**35. What is convolution?** Learned filters slide over local regions to produce feature maps.

**36. What is padding?** Adding boundary values to control output spatial dimensions.

**37. Why ReLU?** Nonlinearity max(0,x), enabling nonlinear representations.

**38. Why pooling?** Reduce spatial size and computation, retain salient features.

**39. What is adaptive average pooling?** Produce a fixed spatial output size, here 4×4.

**40. What does flatten do?** Converts feature maps into a vector for the classifier.

**41. Why fully connected layers?** Combine learned features into class logits.

**42. How many output neurons?** Eight, one per emotion.

**43. What is a logit?** Unnormalized class score.

**44. What does softmax do?** Converts logits into nonnegative scores summing to one; not necessarily calibrated probabilities.

**45. What is cross entropy?** Negative log of the predicted probability assigned to the true class; PyTorch CrossEntropyLoss accepts raw logits.

**46. Example loss?** True-class probability .15 gives -ln(.15) ≈ 1.897.

**47. What is forward propagation?** Compute predictions through model layers.

**48. What is backpropagation?** Compute gradients of loss using the chain rule.

**49. Is backprop the optimizer?** No. Backprop computes gradients; optimizer updates parameters.

**50. What is learning rate?** Controls update scale. Recorded workflow used .001; verify exact experiment configs.

**51. What is AdamW?** Adaptive gradient optimizer with decoupled weight decay.

**52. What is an epoch?** One pass through training data.

**53. What is a batch?** Subset processed before an optimizer update. Verify actual batch sizes from notebook.

**54. Why dropout?** Randomly suppress activations during training to regularize; disabled in evaluation.

**55. Were pretrained models used?** No, both CNNs were trained from scratch.

**56. How many parameters?** 89,416 per CNN in the recorded architecture.

**57. How are video frames combined?** Shared CNN extracts each frame's features; mean feature vector feeds classifier.

**58. Why eval and inference mode?** Disable training-specific behavior and unnecessary gradient computation during prediction.

## Fusion and evaluation

**59. What is late fusion?** Combine independently produced prediction scores rather than raw inputs or intermediate features.

**60. How was fusion implemented?** Average two eight-class softmax vectors equally, then argmax.

**61. Is fusion a third trained model?** Not in completed experiments; it is a deterministic combination rule.

**62. Can fusion be correct when both models are wrong?** Yes. A class ranked second by both can become first after averaging.

**63. What is accuracy?** Correct predictions divided by all predictions.

**64. Precision?** TP/(TP+FP), correctness among predictions of a class.

**65. Recall?** TP/(TP+FN), coverage of true examples of a class.

**66. F1?** Harmonic mean 2PR/(P+R), with zero-denominator handling.

**67. Why macro F1?** Equal weight per class despite different class counts.

**68. What is a confusion matrix?** Rows actual labels, columns predicted labels in our convention; diagonal correct.

**69. Random baseline?** Uniform guessing 12.5%; majority-class baseline on full test 13.33%.

**70. What is overfitting?** Model fits training patterns but performs poorly on new data.

**71. What is generalization?** Performance on unseen data; a smaller train/test gap alone does not prove improvement.

**72. Validation versus test?** Validation guides choices; test evaluates after choices are fixed.

## Experiments

**73. Experiment 1?** 16 training samples, actors 1–2; eight test samples actor 3. Audio/video/fusion 25/0/25%.

**74. Experiment 2?** 120 training samples same actors; same eight test samples. 37.5/12.5/25%.

**75. Why not rely on those tests?** Eight examples make estimates unstable; each correct prediction changes accuracy 12.5 points.

**76. Experiment 3?** 1140 train samples from 19 actors; 300 test from actors 5,7,10,13,24.

**77. Experiment 3 accuracy?** Audio 46.33%, video 31.33%, fusion 50.67%.

**78. Macro F1?** .4330, .3011, .4797 respectively.

**79. Why common test?** Evaluate all six saved networks on the same 300 unseen examples without retraining.

**80. Common fusion results?** Exp1 15%, exp2 20%, exp3 50.67%.

**81. Improvement in percentage points?** Exp3 versus exp1 +35.67; versus exp2 +30.67.

**82. Does this isolate dataset size?** No, actor diversity and update count also changed.

**83. Train/test gaps?** Audio 91.84−46.33=45.51 points; video 84.91−31.33=53.58 points.

**84. Which model performed best alone?** Audio on the common test for exp3; this is not a universal claim.

**85. Fusion net improvement over audio?** 152 versus 139 correct, +13/300 = 4.33 points.

**86. How many audio errors did fusion fix?** 22, while harming 9 previously correct audio predictions.

**87. What were the joint correctness groups?** Both correct 44, only audio 95, only video 50, neither 111.

**88. How many fusion successes in those groups?** 44,86,19,3 respectively.

**89. Main combined confusions?** Sad→Calm 15; Fearful→Surprised 14.

**90. Is 50.67% sufficient for real-world use?** No such claim is justified; controlled acted dataset and modest accuracy limit use.

**91. Why not rerun earlier training for histories?** Saved graphs and 11 recovered epoch points exist; full numerical history was lost for exp1/2. A rerun is a new experiment, not recovery.

**92. Next experiment?** Proposed 15 train actors, 4 validation actors, 5 retained test actors; compare controlled improvements.

**93. What improvements?** Training-only augmentation, dropout, early stopping, validation-selected fusion weights.

**94. Can we tune on the existing test?** No. It has already been inspected; fresh independent evaluation is needed for strong final claims.

## Engineering (planned, not implemented)

**95. Why Java and Python?** Java for Android, Python for ML/backend; functional integration via API.

**96. Why Flask?** Lightweight Python web framework; not required by ML and not automatic security.

**97. Why client/server?** Centralize inference and allow app updates independently of model changes.

**98. Three layers?** Presentation, logic, data.

**99. Why OOP?** Separate responsibilities, reuse code and simplify tests.

**100. What is REST?** Resource-oriented HTTP API design; not itself a transport encryption protocol.

**101. Why HTTPS?** TLS protects data in transit and authenticates the server when certificates are verified.

**102. What is multipart/form-data?** HTTP request encoding suitable for file uploads.

**103. Why JSON?** Structured exchange of predictions, scores and metadata.

**104. What is Firebase Authentication?** Managed identity service for registration/login and ID tokens.

**105. What is an ID token?** Signed identity assertion; server must verify it, not trust arbitrary UID from client.

**106. What is Firestore?** NoSQL document database, not relational SQL.

**107. What is saved?** Optional history: user ID, analysis ID, timestamp, three predictions and three score vectors.

**108. Are videos stored?** No permanent server storage planned; temporary files deleted after processing, including failure paths.

**109. How isolate users?** Verify token, enforce ownership on every access, configure rules for direct client access; Admin SDK bypasses rules.

**110. Does local server mean no internet?** No, Firebase requires internet; inference server is on local network.

**111. How secure local TLS?** Configure trusted certificate; do not disable verification.

**112. What errors must be handled?** Unsupported media, missing audio, processing failure, network errors, unauthorized access.

**113. What HTTP codes?** Typical 200 success, 400 invalid request, 401 unauthenticated, 403 forbidden, 500 server error; final API not fixed.

**114. What is a bottleneck?** Stage limiting throughput or dominating latency; measure transfer, preprocessing, inference and total time.

**115. How test concurrency?** Multiple authorized test users, simultaneous requests, measure latency, failures and resource usage.

**116. Why load weights once?** Avoid repeated disk I/O and initialization overhead.

**117. What are app screens?** Login/register, home, record/upload, processing, results, history.

**118. Why show three predictions?** Transparency about model disagreement and fusion.

**119. What is future scope?** Real-time, longer clips, more classes, robustness, cloud hosting and accessibility adaptations; not current commitments.

**120. What is left before submission?** Confirm formal requirements, complete improvement research and engineering, test, document and prepare oral defense. Proposal is not the final project book.
