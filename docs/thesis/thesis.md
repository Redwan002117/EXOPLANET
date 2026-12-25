# Abstract

>The detection of exoplanets from the brightness records of stars is a demanding classification task. Most periodic dips found by the Kepler and TESS space telescopes are not planets but false positives, such as pairs of stars that eclipse each other. Many published classifiers are accurate but hard to compare, because they use different data, and hard to trust, because they do not show why a decision was made.

>In this thesis we build one reproducible pipeline and use it to compare a traditional machine learning model with two deep networks on exactly the same stars. The baseline is an XGBoost classifier with thirty hand-designed features. The second model is a dual-view one-dimensional Convolutional Neural Network (1D CNN) that reads the whole orbit and a close-up of the transit. The third, our main contribution, is a small Bidirectional Long Short-Term Memory network (BiLSTM) with one shared encoder that reads four views of the same signal: all transits, only the odd ones, only the even ones, and the point half an orbit later where an eclipsing binary shows a second dip. The predictions are explained with SHAP values, Grad-CAM maps and attention weights.

>All models are evaluated on {N} real Kepler stars ({NP} with a confirmed planet and {NF} false positives) with five-fold cross-validation repeated three times, so every star is scored only by models that never saw it. The BiLSTM, which also receives measured values such as the size of the signal and the movement of the centre of light, reaches an area under the ROC curve (AUC) of {bi.auc}. The 1D CNN reaches {cnn.auc} and XGBoost {xgb.auc}. {S_ABS} Averaging the BiLSTM and this XGBoost gives an AUC of {blend.auc}. {S_FPSUM} The explanations agree with astronomical practice: the networks concentrate on the transit itself and on signs of a second eclipse.

>**Keywords:** exoplanet detection, transit method, Kepler, light curve classification, XGBoost, 1D convolutional neural network, bidirectional LSTM, SHAP, Grad-CAM, explainable machine learning.

# Acknowledgments

We express our sincere gratitude to our supervisor, Kazi Johir Raihan Suny, and our co-supervisor, Md. Rashedul Islam, for their invaluable guidance throughout this research. We extend special thanks to NASA for providing open access to the Kepler and TESS mission data, and to the developers of Lightkurve, XGBoost, SHAP and PyTorch. We are also thankful to the Department of Computer Science and Engineering at IUBAT for its support. Finally, we are deeply grateful to our families and friends for their unwavering support.

# Chapter 1. Introduction

The discovery of planets beyond our solar system, known as exoplanets, is one of the most transformative achievements of modern astrophysics. Confirming that such a planet exists means finding a very small signal in noisy brightness measurements collected over years. As space-based surveys have grown, astronomers have come to rely on automated machine learning pipelines to screen candidate signals at a scale that manual inspection cannot match (Shallue and Vanderburg, 2018; Thompson et al., 2018). This thesis presents an interpretable, end-to-end machine learning system for exoplanet transit detection, built on data from NASA's Kepler mission (Borucki et al., 2010) and designed to accept data from the Transiting Exoplanet Survey Satellite, TESS (Ricker et al., 2015). It compares three classifiers on the same stars: a gradient-boosted decision tree ensemble (XGBoost), a one-dimensional Convolutional Neural Network (1D CNN) and a Bidirectional Long Short-Term Memory network (BiLSTM).

## 1.1 Background and Motivation

The transit method is the most productive technique for finding exoplanets. When a planet passes in front of its star as seen from Earth, it blocks a small part of the starlight and causes a periodic dip in the star's brightness record, called a light curve. The dip carries physical information: its depth gives the ratio between the size of the planet and the size of the star, while its duration and the time between dips describe the orbit.

NASA's Kepler Space Telescope used this method with extraordinary precision. During its primary mission, from 2009 to 2013, it watched about 150,000 stars in one field near the constellations Cygnus and Lyra, taking one brightness value about every 30 minutes (Koch et al., 2010). TESS, launched in 2018, extends the search to almost the whole sky by observing one sector after another for about 27 days each. It concentrates on bright, nearby stars, which are easier to study further from the ground (Ricker et al., 2015).

These missions produce far more signals than people can inspect. The final Kepler catalogue, Data Release 25 (DR25), contains 34,032 threshold crossing events, meaning periodic dips strong enough to be examined, of which 8,054 were kept as Kepler Objects of Interest (KOIs) and 4,034 were judged to be planet candidates (Thompson et al., 2018). The rest are mostly false positives. The commonest astrophysical ones are eclipsing binaries, which are two stars passing in front of each other, and contamination, where the light of a neighbouring variable star falls into the same pixels. Both can imitate a planet.

Separating the two classes matters. A real planet rejected by mistake may never be studied, while a false positive that is accepted wastes telescope time and distorts statistics about how common planets are. An astronomer also needs to know why a signal was accepted. The motivation of this thesis is therefore twofold: to build a classifier whose accuracy is measured honestly on stars it has never seen, and to accompany every decision with an explanation that can be checked against the physics.

## 1.2 Problem Statement

Machine learning for transit classification has advanced quickly since Shallue and Vanderburg (2018) introduced the AstroNet convolutional network. Three practical problems remain for a student or a small research group.

First, published results are difficult to compare. Each study uses its own selection of stars, its own preprocessing and its own metric, so a difference between two papers may come from the data and not from the model. A controlled comparison requires the same light curves, the same folds and the same measurements for every model.

Second, a single folded light curve hides the evidence that experts use. When all transits are averaged together, the difference between odd and even transits disappears, and a second eclipse half an orbit later is far from the part of the curve that a network concentrates on. These are the classic signs of an eclipsing binary. A model that never receives them clearly cannot learn them.

Third, accuracy alone does not create trust. Without an explanation, an astronomer cannot tell whether a network has recognised a planet or has learned a side effect of how the dataset was put together. This thesis addresses the three problems together.

## 1.3 Research Objectives

The specific objectives of this research are as follows:

- To develop a preprocessing pipeline that downloads raw light curves from the NASA archive, removes slow changes in brightness without damaging the transits, and produces phase-folded sequences of fixed length (2,000 points).
- To build a documented dataset of confirmed planets and known false positives in which both classes pass the same selection rules and no star appears twice.
- To extract thirty physically motivated features from each light curve and train an XGBoost classifier as an interpretable baseline, with a Random Forest as a second reference.
- To implement a dual-view 1D CNN that reads the complete orbit and a close-up of the transit.
- To design a BiLSTM that reads the four views used by experts (all, odd, even and secondary) through one shared encoder, and to measure what each part contributes with an ablation study.
- To explain the predictions with SHAP values, Grad-CAM maps and attention weights, and to compare the explanations with astronomical knowledge.
- To compare all models on unseen stars using identical splits, repeated cross-validation and confidence intervals.
- To provide an interactive browser-based prototype that shows light curves, predictions and explanations for individual stars.

## 1.4 Scope and Limitations

This study covers the binary classification of periodic transit-like signals as either a planet (class 1) or a false positive (class 0). It assumes that a search has already found the signal, so its period and time of transit are known. The following boundaries define the scope of the work:

- Data source: NASA Kepler long-cadence light curves (one value about every 30 minutes) from the first ten observing quarters of each star.
- Target identifiers: Kepler Objects of Interest in the KOI format, for example K00069.01.
- Label source: the disposition in the NASA Exoplanet Archive. Only firm labels (CONFIRMED and FALSE POSITIVE) are used. Signals that are still CANDIDATE have no known answer and are left out.
- Signals: orbital period between 0.5 and 100 days and a signal-to-noise ratio of at least 10, for both classes.
- Model scope: tree ensembles (XGBoost and Random Forest), a dual-view 1D CNN and a BiLSTM. Transformer models are outside the scope of this study.

The principal limitations of the study are the following:

(i) The evaluation uses Kepler stars only. The software can read TESS light curves, but no claim is made about accuracy on TESS data.

(ii) The dataset contains {NP} planets and {NF} false positives, which are all signals that pass the selection rules. In a real survey the share of false positives is even higher, so precision would be lower there at the same decision threshold.

(iii) Weak signals with a signal-to-noise ratio below 10 are excluded. They are the hardest cases, and the reported scores do not apply to them.

(iv) The labels come from the archive. Some of them were produced with the help of automated tests that also look for odd-even differences, secondary eclipses and movements of the centre of light, so the models partly learn to reproduce that expert process.

## 1.5 Significance of the Study

This work sits between machine learning and observational astronomy. It shows how much of the performance of a deep network comes from the network and how much comes from the information it is given, a question that a comparison of published scores cannot answer. The proposed BiLSTM has about 15,700 trainable parameters, twelve times fewer than the 1D CNN used here, and trains on an ordinary computer without a graphics card.

This matters for institutions with limited resources, which is the setting of this thesis at IUBAT, Bangladesh. All data are public, all software is free, and the complete experiment can be repeated on a normal desktop computer or in Google Colab. The interactive prototype needs no installation and can be used offline for teaching and outreach.

In a wider scientific context, the Grad-CAM and attention maps link the decision of a network to visible parts of the light curve. They make it possible to check that a model looks at the transit and at the secondary eclipse, and not at unrelated noise. Figure 1.1 shows the complete system.

![Figure 1.1: Flowchart of the System](fig_flowchart.png){5.9}

## 1.6 Introduction Stages Summary

Table 1.1 maps the standard introduction stages of a BCSE thesis report, as specified in the IUBAT thesis template, to the content developed in this chapter.

Table 1.1: Introduction Stage Mapping for This Thesis
widths: 1.35 4.65
noheader
| A1. The background | Exoplanet science has moved from single discoveries to large space surveys. Kepler and TESS have observed hundreds of thousands of stars and produce more signals than people can inspect. |
| A2. Literature context | Existing methods range from random forests with hand-designed features (McCauliff et al., 2015) to deep networks such as AstroNet (Shallue and Vanderburg, 2018) and ExoMiner (Valizadegan et al., 2022). Their results are hard to compare directly because data and metrics differ. |
| A3. Scope | Binary classification of periodic signals in Kepler light curves into planets and false positives, using public data with firm labels. |
| b1. Present situation | Accurate vetting systems exist, but they usually need many specialised inputs and large computing resources, and small open-source projects often report scores without a strict test on unseen stars. |
| b2. Gap identified | A controlled comparison of XGBoost, a 1D CNN and a compact recurrent network on identical stars, combined with an ablation study and explanations for all three. |
| c1. Importance | A transparent and reproducible pipeline allows institutions with limited resources to take part in exoplanet vetting. |
| c2. Research questions | (a) Do deep networks beat XGBoost on the same stars? (b) Which inputs matter most? (c) Do the explanations agree with the physics of transits? |
| c3. Research objectives | Build the dataset and preprocessing; train and compare the models; measure the value of each input; explain the predictions; provide a prototype. |
| c4. Thesis outline | Chapter 2 reviews the literature. Chapter 3 presents the methodology and dataset. Chapter 4 reports and discusses the results. Chapter 5 concludes. |
| c5. Methodology summary | Light curves are detrended and phase-folded. Thirty features feed XGBoost, two views feed the 1D CNN and four views feed the BiLSTM. All are tested with three repetitions of five-fold cross-validation. |

## 1.7 Organisation of the Thesis

Chapter 2 reviews the literature and identifies the research gap. Chapter 3 describes the research design, the data, the preprocessing, the three models, the evaluation method and the prototype. Chapter 4 presents and discusses the results. Chapter 5 concludes the thesis, states its limitations and proposes future work.

# Chapter 2. Literature Review

The automatic identification of exoplanets in light curves has been an active research topic since the first space-based surveys. This chapter reviews the main approaches, with a focus on Kepler and TESS data. For each study we describe the method, the data, the reported result and the main limitation, in order to define the gap that the present work addresses. The reported scores are quoted as the authors define them; because the datasets and metrics differ, they should not be ranked against each other.

## 2.1 Traditional Machine Learning Approaches

Before deep learning, transit signals were classified with features designed by experts. McCauliff et al. (2015) trained a random forest (Breiman, 2001) on Kepler threshold crossing events, using attributes calculated by the Kepler pipeline, such as signal strength and measures of the position of the light. They reported an overall error rate of 5.85% and an error rate of 2.81% for planet candidates. The study showed that good features combined with an ensemble of trees are a strong solution, although the features depend on a large and specialised processing pipeline.

The official Kepler catalogue uses a different approach. The Robovetter described by Thompson et al. (2018) is a set of explicit rules that imitates the decisions of human experts, for example by testing whether odd and even transits have the same depth and whether a second eclipse is present. Every decision comes with a stated reason. The rules, however, had to be written and tuned by hand for the Kepler mission.

Armstrong, Gamper and Damoulas (2021) compared several models, including a Gaussian process classifier, random forests and neural networks, on the Kepler catalogue. They aimed at validation, which means calculating a reliable probability that a signal is a planet, and validated 50 new planets. Their work shows the value of combining different types of model and of calibrated probabilities. XGBoost, introduced by Chen and Guestrin (2016), is a widely used gradient-boosted tree method that performs well on tabular data of moderate size, which is why it serves as the baseline in this thesis.

## 2.2 Deep Convolutional Neural Network Methods

Shallue and Vanderburg (2018) introduced AstroNet, a convolutional neural network that reads two versions of the folded light curve: a global view of the complete orbit and a local view of the transit. On its test set, AstroNet ranked a plausible planet signal above a false positive 98.8% of the time. This is a measure of ranking and is often quoted incorrectly as an accuracy. The two-view design has influenced most later work, including the 1D CNN in this thesis.

Ansdell et al. (2018) added scientific knowledge to this design. Their network, Exonet, also receives the movement of the centre of light during the transit and the properties of the star. On Kepler DR25 data it achieved an accuracy of 97.5% and an average precision of 98.0%, compared with 95.8% and 95.5% for AstroNet. The study is important for this thesis because it shows that better inputs can improve a network as much as a better architecture.

Dattilo et al. (2019) adapted the method to K2, the second phase of the Kepler mission, whose data contain stronger instrumental errors. Their network, AstroNet-K2, reached an accuracy of 98% on its test set and helped to find two new super-Earths. Yu et al. (2019) produced the first network trained and tested on real TESS data. It achieved an average precision of 97.0% in triage, which separates eclipse-like signals from noise, but only 69.3% in vetting, which separates planets from other astrophysical signals. The difference between the two numbers shows how much harder the second task is. Chintarungruangchai and Jiang (2019) compared five types of network, with and without phase folding, on Kepler DR25 light curves, and recommended a two-dimensional convolutional network combined with folding.

The most accurate published system is ExoMiner (Valizadegan et al., 2022). It has a separate branch for each diagnostic test that an expert would examine, including odd and even transits, the secondary eclipse, the centre of light and stellar parameters. It was used to validate 301 new planets. On a common Kepler dataset the authors reported a precision of 0.968 and a recall of 0.974 for ExoMiner, compared with 0.861 and 0.885 for AstroNet. The BiLSTM proposed in this thesis follows the same idea of giving the network expert diagnostics, but on a much smaller scale.

## 2.3 Recurrent and Other Sequence Methods

A light curve is a time series, so networks designed for sequences are a natural choice. The Long Short-Term Memory network (Hochreiter and Schmidhuber, 1997) keeps an internal memory while it reads a sequence. The bidirectional form (Schuster and Paliwal, 1997) reads the sequence in both directions, so each point is interpreted using what comes before and after it. This suits a transit, whose beginning and end are equally informative.

Pearson, Palafox and Griffith (2018) trained supervised neural networks to recognise transits in noisy light curves. Their convolutional network was more accurate than the traditional least-squares method, and it recovered periodic transits in Kepler light curves without fitting a transit model. More recently, Thomas et al. (2025) combined convolutional layers, a BiLSTM and an attention mechanism for Kepler data and reported an F1-score of 0.910 and an AUC of 0.984. Such combined networks read one folded curve. In contrast, this thesis applies the same recurrent encoder to several diagnostic views, so that the network can compare them.

## 2.4 Explainability in Exoplanet Classification

High scores are not sufficient for scientific use. Astronomers need to judge whether a decision is reasonable and which signals deserve further observation. Grad-CAM, proposed by Selvaraju et al. (2017) for images, uses the gradients of the last convolutional layer to show which part of the input supports a decision. It can be applied to one-dimensional signals without difficulty, and then highlights a time interval of the light curve. SHAP values (Lundberg and Lee, 2017) divide a prediction fairly among the input features and can be calculated exactly for tree ensembles. In a recurrent network with attention, the attention weights show how strongly each time step contributes to the summary that is classified, although a high weight is not a proof of cause.

Valizadegan et al. (2022) also studied which diagnostic branches of ExoMiner influence a decision. In smaller open-source projects, however, explanations are often missing, or are shown for a few selected stars without a check of whether the model performs well on unseen data. An explanation is useful only if the underlying model has been tested properly.

## 2.5 Summary & Research Gap

Table 2.1 summarises the main works reviewed. Three points follow from it. First, the strongest systems provide the network with expert diagnostics and not only with a folded curve. Second, traditional ensembles remain competitive when their features are good. Third, the scores are based on different datasets and metrics, so they do not show whether the architecture or the input is responsible for a good result.

This thesis addresses the gap by comparing a traditional ensemble, a 1D CNN and a compact BiLSTM on identical stars and identical splits, by removing one input at a time to measure its value, and by explaining all three model types. The complete code and the list of stars are reproducible from public data.

Table 2.1: Comparative Summary of Exoplanet Transit Detection Literature
widths: 1.15 1.4 1.05 1.35 1.05
| Ref | Method / Contribution | Dataset Used | Key Results | Limitations |
| McCauliff et al. (2015) | Random forest with attributes from the Kepler pipeline | Kepler threshold crossing events | Overall error 5.85%; planet candidate error 2.81% | Needs many attributes from a specialised pipeline |
| Shallue & Vanderburg (2018) | AstroNet: deep CNN with a global and a local view | Kepler DR24 events | Planet ranked above false positive 98.8% of the time | Reads only the folded curve |
| Ansdell et al. (2018) | AstroNet extended with centre-of-light movement and star properties | Kepler DR25 | Accuracy 97.5%; average precision 98.0% | Needs extra inputs for every target |
| Pearson et al. (2018) | Supervised neural networks for transits | Simulated light curves; Kepler examples | CNN more accurate than least squares | Detects transits; does not separate planets from eclipsing binaries |
| Thompson et al. (2018) | Robovetter: explicit rules that imitate experts | Kepler DR25 | 8,054 KOIs; 4,034 planet candidates | Rules tuned by hand for one mission |
| Dattilo et al. (2019) | AstroNet-K2: CNN for K2 data | K2 | Accuracy 98%; two new super-Earths | Built for one mission phase |
| Yu et al. (2019) | Modified AstroNet for TESS | Real TESS data | Average precision 97.0% (triage), 69.3% (vetting) | Vetting is much weaker than triage |
| Chintarungruangchai & Jiang (2019) | Comparison of five network types, including a 2D CNN with folding | Kepler DR25 | 2D CNN with folding recommended | No comparison with feature-based models |
| Armstrong et al. (2021) | Gaussian process and other classifiers for validation | Kepler catalogue | 50 new validated planets | Depends on catalogue features |
| Valizadegan et al. (2022) | ExoMiner: one branch per expert diagnostic | Kepler DR25 | Precision 0.968; recall 0.974; 301 new planets | Large model with many specialised inputs |
| This Work | XGBoost, dual-view 1D CNN and four-view BiLSTM on identical stars, with SHAP, Grad-CAM and attention | {N} Kepler stars | AUC {bi.auc} (BiLSTM), {blend.auc} (average with XGBoost) | Kepler data only; weak signals excluded |

# Chapter 3. Research Methodology

This chapter describes the complete method. The pipeline has six stages: (1) data acquisition, (2) preprocessing, (3) calculation of features and diagnostic views, (4) training of the three models, (5) evaluation on unseen stars, and (6) explanation of the predictions. The implementation consists of Python programs, a Google Colab notebook (exoplanet_colab.ipynb) and an interactive HTML prototype (exoplanet_prototype.html).

## 3.1 Research Design

This study uses a quantitative, experimental design. The research questions are the following: (a) Do a 1D CNN and a BiLSTM classify Kepler transit signals better than XGBoost when all models use the same stars and the same splits? (b) Which inputs contribute most to performance: the secondary view, the comparison of odd and even transits, the measured size of the signal, the movement of the centre of light, or the properties of the star? (c) Do SHAP values, Grad-CAM maps and attention weights point to physically meaningful parts of the signal? A supervised binary classification paradigm is used throughout, with label 1 for confirmed planets and label 0 for known false positives.

To answer question (b), an ablation study is carried out: one component is removed or added at a time while everything else stays the same. The stars, folds, training rules and decision threshold are identical for all variants.

## 3.2 Data Acquisition

Light curves are downloaded from the public Kepler archive of the Mikulski Archive for Space Telescopes (MAST). For each star, the long-cadence files of the first ten observing quarters are used, which cover about two and a half years. Measurements that the mission has flagged as unreliable are removed, and each quarter is divided by its median, so quarters with different brightness levels can be joined. The Colab notebook can also obtain light curves with the Lightkurve library (Lightkurve Collaboration, 2018).

The identifier of the star, the orbital period, the time of the first transit, the transit duration and the disposition are read from the cumulative KOI table of the NASA Exoplanet Archive through its Table Access Protocol (TAP) service. The radius and temperature of each star are taken from the DR25 stellar catalogue (Mathur et al., 2017), which describes all Kepler targets in a uniform way. Every downloaded file is stored on disk, and the program stops with an error if more than 5% of the requested stars cannot be prepared, so that a network failure cannot silently change the balance of the classes.

## 3.3 Preprocessing Pipeline

Each light curve is processed in the following order before it is given to any model:

1. Cleaning: Missing and flagged measurements are removed and each quarter is normalised to a median of 1.0.
2. Detrending: Slow changes in brightness, caused by star spots and by the instrument, are estimated with a Savitzky-Golay filter (Savitzky and Golay, 1964) of order 2, and the light curve is divided by this trend. The filter window is five times the transit duration and at least one day. The primary transit and the point half an orbit later are hidden from the filter. This is important: in our tests, a filter that could see the secondary eclipse removed about 40% of it.
3. Phase folding: Each time t is converted to a phase using the period P and the transit time T₀, phase = ((t − T₀)/P + 0.5) mod 1, so the transit is always at phase 0.5. The curve is reduced to 2,000 points by taking the median in each bin. Empty bins are filled by linear interpolation.
4. Diagnostic views: Four short sequences of 101 points are cut from the detrended curve, each 5 transit durations wide: the primary view (all transits), the odd transits only, the even transits only, and the secondary view, centred half an orbit later. All four are divided by the depth of the primary transit, so that differences in depth between the views are preserved.

Detrending is done before folding. In the opposite order, the slow changes of different orbits are mixed and can no longer be removed. Figure 3.1 shows the steps for the confirmed planet K00069.01.

![Figure 3.1: Preprocessing Pipeline for K00069.01](fig_preprocessing.png){5.6}

Figure 3.2 shows why four views are useful. For the confirmed planet, the odd and even transits are equal and nothing happens half an orbit later. For the false positive, the primary dip is V-shaped, and the secondary view contains a clear second dip. The companion therefore gives off its own light and is a star.

![Figure 3.2: The Four Diagnostic Views of a Planet and of a False Positive](fig_views.png){5.9}

## 3.4 Baseline Model: XGBoost Classifier with SHAP

### 3.4.1 Feature Engineering

The baseline does not read the light curve directly. It uses thirty features calculated from the folded curve, listed in Table 3.1. They describe the size and shape of the dip, the noise, and signs of an eclipsing binary. The odd-even and secondary features are measured on the diagnostic views of Section 3.3, because the odd and even transits can no longer be separated once the curve has been folded.

Table 3.1: Engineered Features for the XGBoost Baseline Classifier
widths: 1.6 2.6 1.8
| Feature Name | Description | Physical Meaning |
| transit_depth | Median flux minus minimum flux | Size of the object |
| transit_duration, transit_fill, transit_count | Share or number of points below half depth | Geometry of the orbit |
| snr, snr_robust, depth_snr | Depth divided by three different measures of noise | Signal quality |
| even_odd_diff | Difference in depth between odd and even transits | Eclipsing binary check |
| secondary_depth, secondary_ratio | Depth half an orbit later, absolute and relative | Light from the companion |
| half_period_depth | Relative dip at both ends of the folded curve | Secondary eclipse check |
| sec03_ratio, sec07_ratio | Relative dip near phase 0.3 and 0.7 | Eclipse in an eccentric orbit |
| flat_fraction, bottom_flatness | Share and scatter of the deepest points | Flat (planet) or pointed bottom |
| vshape_index, ld_proxy | Shape and curvature of the dip | Grazing eclipse; limb darkening |
| ingress_proxy | Steepness of the start and end of the dip | Relative size of the object |
| transit_symmetry | Difference between the two halves of the dip | Asymmetric signals |
| transit_phase_shift | Distance of the deepest point from phase 0.5 | Signal is not where expected |
| centroid_skew, kurtosis | Skewness and kurtosis of the flux values | Shape of the distribution |
| mean, std, fold_quality | Mean, standard deviation and variance of the flux | Total dip area and scatter |
| p5_p95_range, oot_range | Range of all flux and of flux outside the transit | Remaining variability |
| scatter_ratio, in_out_noise_diff | Scatter inside compared with outside the dip | Changing or noisy dips |
| outlier_fraction | Share of extreme points outside the transit | Other events in the orbit |

The name centroid_skew is kept from an early version of the program. The feature is the skewness of the flux values and does not measure the position of the light.

### 3.4.2 Model Configuration and Training

The XGBoost classifier (Chen and Guestrin, 2016) uses 400 trees with a maximum depth of 5, a learning rate of 0.02, a row and column sampling ratio of 0.8 and 0.7, a minimum child weight of 3 and an L2 penalty of 2. These values were fixed before the evaluation and are the same in every fold. A Random Forest with 400 trees and the same thirty features is used as a second reference.

To separate the effect of the model from the effect of its inputs, the tree models are also trained with more information. The first variant adds the eight measured values that the BiLSTM receives (Section 3.5.2). The second variant also adds the four views, each averaged to 20 steps. It uses 700 trees with a learning rate of 0.03 for XGBoost, and extremely randomised trees, a variant of the Random Forest, with 400 trees. The settings of the second variant were chosen in tests on a part of the same stars, so its scores may be slightly optimistic.

### 3.4.3 SHAP Interpretability

The model is explained with SHAP TreeExplainer (Lundberg and Lee, 2017). For each star, SHAP gives every feature a value that states how much the feature moved the prediction towards planet or towards false positive. The summary plot in Chapter 4 is calculated on stars that were not used for training.

## 3.5 Deep Learning Models

### 3.5.1 Dual-View 1D CNN

The 1D CNN follows the two-view idea of AstroNet (Shallue and Vanderburg, 2018) and is implemented in PyTorch. The global branch reads the complete folded curve of 2,000 points. The local branch reads 200 points around the transit, four transit durations wide. Both branches have the same structure: three convolutional layers with 32, 64 and 128 filters, batch normalisation, GELU activation, max pooling and two residual blocks, followed by average pooling. The global branch is summarised in 128 values and the local branch in 64. An attention gate assigns a weight between 0 and 1 to each of the 192 values before the final dense layers. Table 3.2 lists the layers and Figure 3.3 shows the decision process. The network has 189,106 trainable parameters. A second version receives the same information as the BiLSTM: a small convolutional encoder reads the four views, and its output and the measured values are added before the final layers. It has 205,138 parameters.

Table 3.2: Layer-by-Layer Architecture of the Dual-View 1D CNN
widths: 1.7 1.25 1.05 2.0
| Layer | Output Shape (global / local) | Parameters | Notes |
| Input | 1 × 2000 / 1 × 200 | 0 | Folded flux, scaled to a depth of 1 |
| Conv1d + pool 4 | 32 × 500 / 32 × 50 | 288 per branch | Kernel 7, batch normalisation, GELU |
| Residual block | 32 × 500 / 32 × 50 | 6,272 per branch | Two convolutions, dropout 0.15 |
| Conv1d + pool 4 | 64 × 125 / 64 × 12 | 10,368 per branch | Kernel 5, batch normalisation, GELU |
| Residual block | 64 × 125 / 64 × 12 | 24,832 per branch | Two convolutions, dropout 0.15 |
| Conv1d | 128 × 125 / 128 × 12 | 24,832 per branch | Kernel 3; used for Grad-CAM |
| Average pool + dense | 128 / 64 | 16,512 / 8,256 | Dropout 0.35 |
| Attention gate | 192 | 18,672 | Weights between 0 and 1 |
| Dense + output | 64, then 2 | 12,482 | Dropout 0.4, softmax |

![Figure 3.3: CNN Decision Process](fig_cnn.png){4.3}

### 3.5.2 Proposed Four-View BiLSTM

The proposed model, called the Odd-Even BiLSTM in our program, imitates the way an expert examines a signal: compare the odd and even transits, then look for a second eclipse. Figure 3.4 shows its structure. A single bidirectional LSTM (Hochreiter and Schmidhuber, 1997; Schuster and Paliwal, 1997) with 32 units in each direction reads the four views one after another with the same weights. At each of the 101 time steps it receives the flux and the position within the view. Attention pooling then combines the 64 outputs per time step into one vector per view:

= a(t) = softmax(w · h(t)),   e = Σ a(t) h(t)

where h(t) is the output of the BiLSTM at step t, w is a learned vector and e is the summary of the view. The classifier receives three pieces of information: the summary of the primary view (shape of the transit), the absolute difference between the summaries of the odd and even views (mismatch), and the summary of the secondary view. Because the difference is absolute, it does not matter which transit is counted as the first.

The views are scaled to the same depth, so their real size is lost. Measured values are therefore added to the joined vector: the depth, period and duration of the signal; {S_CENT_IN}the radius and temperature of the star; and the size of the transiting object, which follows from the depth and the radius of the star. The size matters because the same depth can mean a planet in front of a small star or another star in front of a large one.

The movement of the centre of light is measured on the detector images. For each transit, the position of the light during the dip is compared with its position just before and after it, after the pointing drift of the telescope has been removed. The shifts are combined for each quarter, because the telescope is turned between quarters. The first number states how significant the shift is, and the second how far away its source appears to be. For 337 stars the shift could not be measured, and both numbers are set to zero.

The scaling constants of all measured values are fixed in advance, so no information from the test stars is used. The complete model has only {bi.params} trainable parameters, because all views share one encoder.

![Figure 3.4: Architecture of the Proposed Four-View BiLSTM](fig_bilstm.png){5.7}

### 3.5.3 Training Configuration

Both networks are trained with the AdamW optimiser and a cross-entropy loss that gives both classes the same total weight. The learning rate is 2 × 10⁻³ with batches of 32 for the BiLSTM and 5 × 10⁻⁴ with batches of 16 for the CNN. Training runs for at most 80 epochs. After each epoch the loss is measured on a validation part, 15% of the training stars, and training stops when it has not improved for 15 epochs. The second version of the CNN uses a learning rate of 10⁻³, batches of 64, and stops after 12 epochs without improvement. The weights with the lowest validation loss are kept. During training, a small amount of random noise is added to the input. For the BiLSTM, views are also reversed in time at random, because a transit looks the same when played backwards. Figure 3.5 shows a typical training run. Both losses fall together, so there is no strong overfitting. The validation loss is lower because noise and dropout are used only during training. In this run the best epoch is the last one allowed, so longer training might still bring a small gain.

![Figure 3.5: Training Curve of the BiLSTM on One Split](fig_training.png){4.9}

### 3.5.4 Grad-CAM and Attention Maps

For the CNN, Grad-CAM (Selvaraju et al., 2017) is adapted to one dimension. The gradient of the planet score is calculated with respect to the output of the last convolutional layer of the local branch and averaged over time to give one weight per filter. The weighted sum of the filters, after negative values are set to zero, is stretched to the length of the input and scaled to a maximum of 1. High values mark the time interval that supports the decision. For the BiLSTM, no additional calculation is needed: the attention weights a(t) of Section 3.5.2 are drawn directly on each view.

## 3.6 Model Evaluation Metrics

The models are evaluated with stratified five-fold cross-validation. The stars are divided into five parts with the same share of planets, and each part is used once as the test set while the other four are used for training and validation. The whole procedure is repeated three times with different random divisions. Every star therefore receives three predictions, each from a model that never saw it. Three rules protect against data leakage: each star appears only once in the dataset, the test part is never used to choose settings or to stop training, and all models use the same divisions.

Table 3.3 lists the metrics. The AUC is the main metric because it does not depend on a threshold. For the other metrics a fixed threshold of 0.5 is used and is not tuned on the test data. Results are given as the mean and standard deviation over the three repetitions. To judge whether two models really differ, the difference in AUC is calculated on 2,000 bootstrap samples of the stars. If the 95% interval of the difference contains zero, the difference is not regarded as proven.

Table 3.3: Evaluation Metrics
widths: 1.1 2.7 2.2
| Metric | Formula | Why Used |
| Accuracy | (TP + TN) / (TP + TN + FP + FN) | Easy to understand; must be compared with the share of the larger class |
| Precision | TP / (TP + FP) | Share of planet predictions that are correct |
| Recall | TP / (TP + FN) | Share of real planets that are found |
| Specificity | TN / (TN + FP) | Share of false positives that are caught |
| F1-score | 2 · Precision · Recall / (Precision + Recall) | Balance between precision and recall |
| AUC | Area under the ROC curve | Chance that a planet is ranked above a false positive |
| MCC | (TP·TN − FP·FN) / √((TP+FP)(TP+FN)(TN+FP)(TN+FN)) | Uses all four outcomes; ranges from −1 to +1 |

TP and TN are correctly classified planets and false positives; FP and FN are the two kinds of error.

## 3.7 Interactive Prototype System

The thesis includes an interactive prototype in the form of a single HTML file (exoplanet_prototype.html) that runs in a web browser. The user selects a star and sees the folded light curve, the close-up with the Grad-CAM values, the four views with the attention weights, the most important SHAP values and the score of every model. The user can also enter the KOI number of another Kepler star. A small local server (server.py) then downloads its light curve, prepares it in the same way as the dataset and runs the trained models. The page is written in plain JavaScript and needs no external framework. It is intended for demonstration and teaching.

The prototype uses models from the continued training described in Section 3.8.1, not the models evaluated in Chapter 4. Its verdict comes from a combined system: a logistic regression weighs the scores of XGBoost, a tree ensemble of the Random Forest type (Extra Trees), the BiLSTM and the CNN. Besides the inputs described above, all four read the four views, the measured values and eleven additional checks. Nine checks come from the light curve, for example the strength of the signal, a V shape and other dips in the orbit. Two compare the times of the signal with signals on other stars in the KOI table, which can reveal light that comes from a neighbouring star. NASA uses a similar comparison to reject signals, so part of the gain is agreement with a known test.

These models learned from 3,120 stars. Another 702 stars decided which versions were kept, and 965 stars were used only for testing. On these 965 stars the combined system reached an accuracy of 97.1%, and the average of the BiLSTM and XGBoost of this thesis 96.4%. The page shows both for every star. These two numbers come from one test group and cannot be compared directly with the cross-validation results in Chapter 4.

Three versions of each model exist. A star that was used for training is scored only by the version that did not see it, and any other star by the average of the three. Fifty example stars are included. The combined system judged three of them wrongly. This share is not a measure of accuracy, because ten of the stars were chosen on which the average of the BiLSTM and XGBoost was wrong.

## 3.8 System Architecture

The system has three loosely connected parts: the processing and training programs, the NASA archives as data providers, and the prototype as the user interface. Figure 1.1 in Chapter 1 shows the flow of data between them.

### 3.8.1 Backend: Python Programs and Google Colab Notebook

The backend is available in two forms. The Python programs were used for all results in this thesis. They build the dataset, train and compare the models, and draw the figures. The Google Colab notebook contains the same preprocessing and the same BiLSTM and is intended for readers who prefer to work in a browser. Two further programs, keep_training.py and improve.py, support continuous improvement. They read the current labels, continue the search for better settings of each model, and replace a model only if a test on a separate group of stars is at least 95% sure that the new one is better. A third group of stars is never used for any decision. The prototype uses the models of this continued search (Section 3.7). No result in Chapter 4 comes from it.

### 3.8.2 Data Provider: NASA Archives

The NASA Exoplanet Archive (2026) provides the KOI table, with the period, transit time, duration and disposition of each signal, and the DR25 stellar catalogue. The light curves themselves come from MAST. Requests are repeated automatically after a network error, and complete files are kept on disk, so an interrupted download continues where it stopped.

### 3.8.3 Frontend: Interactive HTML Prototype

The prototype described in Section 3.7 reads one JSON file per star. Each file contains the folded light curve, the label, the prediction of each model, the Grad-CAM values, the attention weights and the SHAP values. The local server creates the same content for a new star. Because the interface depends only on these files, the models can be changed without changing the interface.

## 3.9 Description of Dataset

The dataset was built for this study from public archives. Table 3.4 summarises the selection, which is the same for both classes, and Figure 3.6 shows the labelling process.

Table 3.4: Dataset Sources and Label Assignment Logic
widths: 2.0 4.0
| Item | Rule |
| Source of light curves | Kepler long-cadence data, first ten quarters, from MAST |
| Source of labels | Cumulative KOI table, NASA Exoplanet Archive |
| Class 1 (planet) | Disposition CONFIRMED: {NP} stars |
| Class 0 (not a planet) | Disposition FALSE POSITIVE: {NF} stars |
| Not used | Disposition CANDIDATE, because the answer is not known |
| Orbital period | 0.5 to 100 days |
| Signal-to-noise ratio | At least 10 |
| Transit duration | Shorter than 20% of the period |
| Stars with several signals | One randomly chosen signal per star |
| Star properties | Radius and temperature from the DR25 stellar catalogue |

![Figure 3.6: Dataset Labelling Process](fig_labels.png){4.4}

### 3.9.1 Kepler Mission Data

Kepler observed its field in periods of about three months called quarters, with one value about every 29.4 minutes in long-cadence mode (Koch et al., 2010). After every quarter the telescope was turned by 90 degrees, so a star falls on a different detector and its measured brightness changes slightly. The pipeline therefore normalises each quarter separately. Each star in the dataset has thousands of measurements, and the limit on the period ensures that several transits are present, which is necessary to compare odd and even ones.

### 3.9.2 TESS Mission Data

TESS observes each sector for about 27 days (Ricker et al., 2015), so many stars show only a few transits. The preprocessing functions accept TESS light curves because all windows are defined in units of the transit duration and not in numbers of measurements. TESS stars are not part of the evaluation in this thesis. A test of how well a model trained on Kepler works on TESS is left for future work.

### 3.9.3 Data Quality and Class Balance

The dataset contains {N} stars, {NP} of class 1 and {NF} of class 0. All signals that pass the rules are used, so there are more false positives than planets. The training loss gives both classes the same total weight, and the AUC does not depend on the class balance. Three problems were found and corrected while the dataset was being built, and they are reported here because they can affect any similar study.

First, some signals in the KOI table belong to stars whose radius and temperature were never measured. The archive then gives the values of the Sun. In our selection this happened only for false positives, so a model could have recognised the class from this artificial value alone. Such stars were removed for all models, and the properties of the others were taken from one uniform catalogue. Second, a network failure during an early download removed only false positives, which led to the 5% rule described in Section 3.2. Third, candidates were labelled as planets in an early version of this project. Some of them are not planets, so candidates are now excluded.

Labels in the archive are updated when new observations become available. The list of stars used here is saved with the results, so the experiment can be repeated exactly.

# Chapter 4. Results and Discussion

This chapter presents the results on the {N} Kepler stars described in Chapter 3. All numbers were measured on stars that the model had not seen during training. The chapter has three parts: performance (Section 4.1), interpretability (Section 4.2) and a discussion in relation to the research questions (Section 4.3).

## 4.1 Performance Metrics

### 4.1.1 Comparison of the Models

Table 4.1 compares the models. Values are the mean over three repetitions, followed by the standard deviation. {S_CMP} Figure 4.1 shows the main metrics side by side, and Figure 4.2 shows the ROC curves.

%TABLE_MAIN%

![Figure 4.1: Bar Chart of Model Comparison](fig_comparison.png){5.8}

![Figure 4.2: ROC Curves on Unseen Stars (Upper Left Part)](fig_roc.png){6.0}

Table 4.2 tests whether the differences are larger than chance. {S_BOOT}

%TABLE_BOOT%

### 4.1.2 The Same Information for Every Model

The models in Table 4.1 do not all receive the same information. Table 4.3 therefore repeats the comparison in three steps: with the light curve only, with the measured values, and with the measured values and the four views. In the first step, the light curve includes the views for the BiLSTM and features measured on the views for the tree models. The networks were not trained with measured values but without the views, so one cell is empty for them. {S_SAME}

%TABLE_SAME%

### 4.1.3 Detection of False Positives

A vetting tool must not only find planets but also reject false signals. Table 4.4 shows how many false positives each model catches at the fixed threshold of 0.5, and Figure 4.3 shows the confusion matrices. {S_FP}

%TABLE_FP%

![Figure 4.3: Confusion Matrices on Unseen Stars](fig_confusion.png){5.6}

The NASA archive also records why a signal was rejected. Table 4.5 compares the detection for each reason. A signal can have more than one reason, so the last column repeats the result for signals with this reason only and gives their number in brackets. The reasons were used only for this analysis and were never given to a model. {S_REASON}

%TABLE_REASON%

The predicted probability also shows which decisions are uncertain. {S_CONF} Table 4.6 gives the values for two levels that were not tuned.

%TABLE_CONF%

### 4.1.4 Ablation Study

Table 4.7 and Figure 4.4 show what happens when parts of the BiLSTM are removed or added. {S_ABL}

%TABLE_ABL%

![Figure 4.4: Contribution of Each Input to the BiLSTM](fig_ablation.png){5.6}

%SECTION_STAR%

%SECTION_CURVE%

## 4.2 Interpretability Examples

The explanations in this section come from models trained on one part of the stars and applied to others. The example stars belong to the test part.

### 4.2.1 Grad-CAM Visualisation

Figure 4.6 shows the Grad-CAM map of the local branch of the CNN for the confirmed planet {gc.star}. The network gives a planet probability of {gc.p}. The highlighted area covers the transit and its edges, while the flat parts on both sides have much less influence. The transit occupies {gc.win}% of the window but receives {gc.in}% of the total importance. The decision is therefore based mainly on the transit signal.

![Figure 4.6: Grad-CAM Visualisation for {gc.star}](fig_gradcam.png){5.5}

### 4.2.2 Attention of the BiLSTM

Figure 4.7 shows the attention weights for a planet and for a false positive. For the planet {at.pl}, attention is concentrated on the flat bottom of the transit, and in the secondary view, where nothing happens, it is spread almost evenly apart from the edge of the view. For the false positive {at.fp}, the attention also falls on the dip in the secondary view. The BiLSTM gives this signal a planet probability of {at.pfp}. This is the same argument an expert would use: a V-shaped dip with a second eclipse indicates a pair of stars.

![Figure 4.7: Attention of the BiLSTM for a Planet and a False Positive](fig_attention.png){5.8}

### 4.2.3 SHAP Summary Plot

Figure 4.8 presents the SHAP summary plot of XGBoost for test stars. Each point is one star. Its colour shows the value of the feature, and its horizontal position shows how strongly the feature pushed the prediction towards planet (right) or false positive (left).

![Figure 4.8: SHAP Summary Plot](fig_shap.png){5.5}

{S_SHAP}

## 4.3 Discussion

{S_DISC}

# Chapter 5. Conclusion

## 5.1 Summary of Findings

{S_CONC}

## 5.2 Limitations

The results are valid for Kepler signals with a period of up to 100 days and a signal-to-noise ratio of at least 10. Weaker signals, which include most Earth-sized planets, are not tested. In a real survey the share of false positives is higher than in our dataset, so precision would be lower. The archive labels are partly based on automated tests similar to our diagnostic views and to the movement of the centre of light. The scores therefore measure agreement with the archive and are probably higher than the accuracy for truly independent labels. A small number of labels may also be wrong.

The evaluation measures how well the models agree with the archive on stars from the same mission. It does not show performance on TESS or on later missions. The networks were compared with fixed settings, and a longer search could change small differences between them. Finally, explanations such as attention weights and Grad-CAM show what a model uses, but they do not prove that its reasoning is physically correct.

## 5.3 Future Work

Building on the findings and limitations of this thesis, the following directions are proposed for future work:

- Cross-mission test: Apply the models to TESS light curves without retraining, then measure how many TESS stars are needed to adapt them.
- Weak signals: Include signals with a signal-to-noise ratio below 10, and add artificially injected transits to measure how many planets are missed.
- Richer diagnostics: Add the difference image, which shows where on the sky the light is lost, and other tests used by ExoMiner.
- Calibrated uncertainty: Adjust the predicted probabilities so that they can be read as real chances, and send uncertain cases to a human expert.
- Independent labels: Test on planets that were confirmed by other methods, to reduce the dependence on automated Kepler tests.
- Deployment as a web application: Move the prototype from the local computer to a permanent public server, and add TESS stars once the models have been tested on them.

# References

~Ansdell, M., Ioannou, Y., Osborn, H.P., et al. (2018) ‘Scientific Domain Knowledge Improves Exoplanet Transit Classification with Deep Learning’, *The Astrophysical Journal Letters*, 869(1), L7.
~Armstrong, D.J., Gamper, J. and Damoulas, T. (2021) ‘Exoplanet Validation with Machine Learning: 50 New Validated Kepler Planets’, *Monthly Notices of the Royal Astronomical Society*, 504(4), pp. 5327–5344.
~Borucki, W.J., Koch, D., Basri, G., et al. (2010) ‘Kepler Planet-Detection Mission: Introduction and First Results’, *Science*, 327(5968), pp. 977–980.
~Breiman, L. (2001) ‘Random Forests’, *Machine Learning*, 45(1), pp. 5–32.
~Chen, T. and Guestrin, C. (2016) ‘XGBoost: A Scalable Tree Boosting System’, in *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*. San Francisco: ACM, pp. 785–794.
~Chintarungruangchai, P. and Jiang, I.-G. (2019) ‘Detecting Exoplanet Transits through Machine-learning Techniques with Convolutional Neural Networks’, *Publications of the Astronomical Society of the Pacific*, 131(1000), 064502.
~Dattilo, A., Vanderburg, A., Shallue, C.J., et al. (2019) ‘Identifying Exoplanets with Deep Learning. II. Two New Super-Earths Uncovered by a Neural Network in K2 Data’, *The Astronomical Journal*, 157(5), 169.
~Hochreiter, S. and Schmidhuber, J. (1997) ‘Long Short-Term Memory’, *Neural Computation*, 9(8), pp. 1735–1780.
~Koch, D.G., Borucki, W.J., Basri, G., et al. (2010) ‘Kepler Mission Design, Realized Photometric Performance, and Early Science’, *The Astrophysical Journal Letters*, 713(2), pp. L79–L86.
~Lightkurve Collaboration (2018) *Lightkurve: Kepler and TESS Time Series Analysis in Python*. Astrophysics Source Code Library, record ascl:1812.013.
~Lundberg, S.M. and Lee, S.-I. (2017) ‘A Unified Approach to Interpreting Model Predictions’, in *Advances in Neural Information Processing Systems 30*. Long Beach: Curran Associates, pp. 4765–4774.
~Mathur, S., Huber, D., Batalha, N.M., et al. (2017) ‘Revised Stellar Properties of Kepler Targets for the Q1–17 (DR25) Transit Detection Run’, *The Astrophysical Journal Supplement Series*, 229(2), 30.
~McCauliff, S.D., Jenkins, J.M., Catanzarite, J., et al. (2015) ‘Automatic Classification of Kepler Planetary Transit Candidates’, *The Astrophysical Journal*, 806(1), 6.
~NASA Exoplanet Archive (2026) *Kepler Objects of Interest Cumulative Table*. Available at: https://exoplanetarchive.ipac.caltech.edu/ (Accessed: December 2026).
~Pearson, K.A., Palafox, L. and Griffith, C.A. (2018) ‘Searching for Exoplanets Using Artificial Intelligence’, *Monthly Notices of the Royal Astronomical Society*, 474(1), pp. 478–491.
~Ricker, G.R., Winn, J.N., Vanderspek, R., et al. (2015) ‘Transiting Exoplanet Survey Satellite (TESS)’, *Journal of Astronomical Telescopes, Instruments, and Systems*, 1(1), 014003.
~Savitzky, A. and Golay, M.J.E. (1964) ‘Smoothing and Differentiation of Data by Simplified Least Squares Procedures’, *Analytical Chemistry*, 36(8), pp. 1627–1639.
~Schuster, M. and Paliwal, K.K. (1997) ‘Bidirectional Recurrent Neural Networks’, *IEEE Transactions on Signal Processing*, 45(11), pp. 2673–2681.
~Selvaraju, R.R., Cogswell, M., Das, A., Vedantam, R., Parikh, D. and Batra, D. (2017) ‘Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization’, in *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*. Venice: IEEE, pp. 618–626.
~Shallue, C.J. and Vanderburg, A. (2018) ‘Identifying Exoplanets with Deep Learning: A Five-planet Resonant Chain around Kepler-80 and an Eighth Planet around Kepler-90’, *The Astronomical Journal*, 155(2), 94.
~Thomas, B., Bhat M, V., Mohammed, S.A., et al. (2025) ‘Identifying Exoplanets with Deep Learning: A CNN and RNN Classifier for Kepler DR25 and Candidate Vetting’, *arXiv preprint*, arXiv:2509.04793.
~Thompson, S.E., Coughlin, J.L., Hoffman, K., et al. (2018) ‘Planetary Candidates Observed by Kepler. VIII. A Fully Automated Catalog with Measured Completeness and Reliability Based on Data Release 25’, *The Astrophysical Journal Supplement Series*, 235(2), 38.
~Valizadegan, H., Martinho, M.J.S., Wilkens, L.S., et al. (2022) ‘ExoMiner: A Highly Accurate and Explainable Deep Learning Classifier That Validates 301 New Exoplanets’, *The Astrophysical Journal*, 926(2), 120.
~Yu, L., Vanderburg, A., Huang, C., et al. (2019) ‘Identifying Exoplanets with Deep Learning. III. Automated Triage and Vetting of TESS Candidates’, *The Astronomical Journal*, 158(1), 25.
