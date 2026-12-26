---
title: "Joint Estimation of Macro Effects and Question Dependence for Bottom-Up Stress Testing of Obligor Credit Grades"
author: "[Author name and affiliation]"
date: "Submitted to QRD 2027, Conference on Quant, Risk & Data, IIT Bombay, March 2027"
abstract: |
  Lenders assess an obligor's creditworthiness by asking $n$ questions on qualitative factors and scoring each response. A logistic function turns the weighted score into a probability, which maps to a credit grade. Stress testing the grade requires projecting all responses together, because they move together in a downturn. We estimate the macroeconomic effects and the dependence between questions in one likelihood. A common stress factor carries that dependence, so we need no separate correlation matrix or copula step. We fix the transition thresholds at their per-question estimates. Gauss–Hermite quadrature integrates out the common and question-specific factors. A monotone allocation rule then gives each obligor responses, and hence a grade, under each scenario. We test the response model on simulated data with known truth. The joint model has the lowest training BIC. It does not improve held-out accuracy: a two-stage benchmark scores higher. Its value is one coherent structure from scenario to grade. Experiments with rarer migrations, other data-generating processes, scarce data and stronger dependence keep this ranking. The joint model loses ground only with scarce data or two independent factors. Code and a ten-year sample data set are public.
---

# Introduction

Banks and other lenders define the creditworthiness of an obligor through $n$ questions, each covering a qualitative factor such as management quality, market position or reporting quality. The response of obligor $i$ to question $q$ in quarter $t$, $Y_{iqt}$, is ordinal, from 1 (best) to $K_q$ (worst), where $K_q$ is 3 or 4. Each response $k$ earns a score $s_q(k)$, and a better response earns a higher score. The final score is the weighted sum:

$$S_{it}=\sum_{q=1}^{n} w_q\, s_q(Y_{iqt}),\qquad w_q\ge 0,\quad \sum_{q=1}^{n} w_q=1.$$

A given logistic function turns the score into a probability of default, which maps to a credit grade:

$$p_{it}=\frac{1}{1+e^{-(\alpha-\beta S_{it})}},\qquad \beta>0,\qquad G_{it}=g(p_{it}).$$

The lender supplies $\alpha$, $\beta$ and the grade scale $g$. A change in one response can therefore move the grade. Grade movement under stress is what the credit analyst wants to see. With the allocation rule of Section 4.5, a more severe overlay never improves an obligor's grade.

This matters because supervisors require forward-looking stress tests of differing severity [@bcbs2018], and ratings drive provisions, pricing and capital. Under-projecting stress leaves lenders short of capital, which can cut credit to households and small firms. Over-projecting stress withholds credit when the economy needs it.

The questions are not independent. A weak quarter can lower management quality, market position and reporting quality at once. A common approach models each question alone and then estimates their dependence in a separate step. That step needs its own data and assumptions, and it ignores the error in the first step. We instead place a common stress factor inside the likelihood. Its loadings are estimated together with the macroeconomic effects, so the dependence follows directly from the fitted model.

The data make the task hard. A typical portfolio has about 70 quarters of history. Only 10 to 15 percent of responses change in any quarter. The analyst must choose two or three macroeconomic variables (MEVs) from several hundred transformations.

The novelty lies in the structure, not in a new estimator or a gain in accuracy. We have also applied this approach to confidential portfolios with only 5 to 10 percent transitions a year, where it backtested very well. We cannot disclose those data, so the evidence in this paper rests on simulation.

We make five contributions.

1. We estimate macroeconomic effects and dependence between questions jointly, with no separate dependence step (Section 4.2).
2. We build stressed grades bottom-up, from each response to the score, probability and grade.
3. We use the same common factor as a severity overlay, without any autoregressive dynamics (Section 4.4).
4. We combine sign, same-series and diversity rules for MEVs with a monotone allocation of responses (Sections 4.3 and 4.5).
5. We stress the response model with rarer migrations, other data processes, scarce data and changed dependence (Section 7).

Section 3 describes the simulated data. Section 5 sets out the benchmark design. Section 6 reports results, Section 7 reports the robustness experiments, Section 8 shows scenarios, and Section 9 states limits.

# Related work

Ordinal regression models the cumulative probability of a response with a logistic link [@mccullagh1980; @agresti2010]. Credit risk models use the same structure. The one-factor model of Vasicek links a latent systematic factor to default [@vasicek2002]. Gordy shows that this model underlies the Basel capital rules [@gordy2003]. Belkin, Suchower and Forest condition a rating transition matrix on one latent credit-cycle index [@belkin1998]. Wilson links default and migration rates to macroeconomic variables [@wilson1998]. Nickell, Perraudin and Varotto show that transition matrices change over the business cycle [@nickell2000]. Bangia and coauthors use regimes of the economy to stress-test migration matrices [@bangia2002].

Joint estimation of latent and macroeconomic effects is established. McNeil and Wendin fit generalised linear mixed models of default risk with serially correlated random effects and a macroeconomic proxy [@mcneil2007]. Koopman, Lucas and Monteiro model rating transitions with a latent dynamic factor [@koopman2008]. We do not claim a new estimator. We apply joint estimation to a set of qualitative questions, where one factor gives their dependence. The same factor drives the overlay, and allocation carries each response to a grade. We use Gauss–Hermite quadrature to integrate the random effect [@breslow1993; @pinheiro1995; @liu1994; @abramowitz1964]. Penalised regression is a common remedy when candidates outnumber observations [@tibshirani1996; @zou2005]. We do not use it, because the sign and diversity rules need a discrete search over small combinations.

# Data

## Why we simulate

The motivating portfolio is confidential, so we cannot publish it. We therefore simulate a panel with known parameters. Known truth lets us check whether the method recovers the right variables, signs and common factor. The repository holds the generator and the ten-year sample.

## Design of the sample

The sample covers 40 quarters, from 2015Q1 to 2024Q4. It holds 200 obligors and 8 questions, so it has 64,000 obligor-question-quarter records. Five questions have four responses and three have three. Table 1 gives the migration rates. They lie between 11 and 17 percent, as in the motivating portfolio.

The macro block has 3 regions and 11 variables, which gives 33 base series. Four transformations of each series give 132 candidate MEVs. They are the year-on-year change, a four-quarter moving average, a one-quarter lag and a lagged moving average. A macro factor with two stress episodes (around 2018–19 and 2022–23) drives the series.

Each question has its own true MEVs, a loading on the common factor and an idiosyncratic noise term. Each obligor carries a persistent frailty, which all questions share. The fitted model ignores the frailty, so the data are mildly misspecified for the model.

: **Table 1.** Sample data by question. K is the number of responses. Migration is the share of records whose response differs from the lagged response.

| Question | K | Records | Migration | Downgrade | Upgrade |
|:--|--:|--:|--:|--:|--:|
| Q1 | 4 | 8,000 | 17.3% | 9.1% | 8.2% |
| Q2 | 4 | 8,000 | 15.2% | 9.0% | 6.2% |
| Q3 | 4 | 8,000 | 16.9% | 8.5% | 8.4% |
| Q4 | 4 | 8,000 | 14.0% | 8.2% | 5.8% |
| Q5 | 4 | 8,000 | 14.4% | 8.5% | 5.9% |
| Q6 | 3 | 8,000 | 11.4% | 6.8% | 4.6% |
| Q7 | 3 | 8,000 | 13.2% | 7.2% | 6.0% |
| Q8 | 3 | 8,000 | 12.1% | 6.9% | 5.2% |

# Method

## Model

Let $Y_{q,t+1}$ be the response to question $q$ in quarter $t+1$. Let $l$ be the response one quarter earlier. Responses run from 1 to $K_q$, and $K_q$ is the worst. The cumulative probability follows an ordered logit with thresholds that depend on the lagged response:

$$P(Y_{q,t+1} \le j \mid Y_{qt}=l, Z_{qt}) = \Lambda(C_{q,lj} - Z_{qt}), \qquad \Lambda(x)=\frac{1}{1+e^{-x}}. \tag{1}$$

The thresholds increase in $j$ for each row $l$. A higher $Z_{qt}$ means more stress, and it shifts probability towards worse responses. Row-specific thresholds let every row of the migration matrix match its own persistence. A single shared threshold set over-predicts downgrades in calm years, so we keep it only as a benchmark.

The latent factor splits into three parts:

$$Z_{qt} = \gamma_q^{\top} x_{qt} + a_q c_t + b_q e_{qt}. \tag{2}$$

Here $x_{qt}$ holds the standardised MEVs chosen for question $q$. The common factor $c_t$ and the question-specific noise $e_{qt}$ are independent standard normal variables. The loading $a_q$ is non-negative and $b_q$ is positive.

## Likelihood

Responses collapse to counts. Let $N_{qtly}$ count the obligors that move from $l$ to $y$ in quarter $t$. Given $Z_{qt}=z$, obligors are independent, and the quarter likelihood is

$$L_{qt}(z)=\prod_{l,y} p_{q,ly}(z)^{N_{qtly}}, \qquad p_{q,ly}(z)=\Lambda(C_{q,ly}-z)-\Lambda(C_{q,l,y-1}-z). \tag{3}$$

For one question without a common factor, we write $Z_t=\gamma^{\top}x_t+\sigma u_t$ and integrate out $u_t$:

$$\ell(\theta)=\sum_{t=1}^{T}\log\int L_t(\gamma^{\top}x_t+\sigma u)\,\varphi(u)\,du \;\approx\; \sum_{t=1}^{T}\log\sum_{m=1}^{M} w_m L_t(\gamma^{\top}x_t+\sigma u_m). \tag{4}$$

The nodes $u_m$ and weights $w_m$ come from Gauss–Hermite quadrature with $M=30$. We compute the sum with the log-sum-exp trick for numerical stability. Integrating out $u_t$ leaves a small set of structural parameters: the thresholds, $\sigma$ and $\gamma$. No quarter-specific parameter remains, so a short history suffices. On the sample, 30 nodes differ from 120 nodes by less than 0.01 log-likelihood units. The sample has 200 obligors per question and quarter.

The joint model is our proposal. The common factor links the questions within a quarter, so one likelihood covers all of them:

$$\ell(\theta)=\sum_{t=1}^{T}\log\int \varphi(c)\prod_{q}\left[\int L_{qt}\big(\gamma_q^{\top}x_{qt}+a_q c+b_q e\big)\varphi(e)\,de\right]dc. \tag{5}$$

We use 15 nodes per factor. We fix the thresholds at their per-question estimates and estimate $\gamma_q$, $a_q$ and $b_q$ jointly with L-BFGS-B [@byrd1995]. The bounds keep each $\gamma$ at its expected sign.

The loadings define the dependence. For two questions $q\ne r$, the correlation of their latent factors, given the MEVs, is

$$\rho_{qr}=\frac{a_q a_r}{\sqrt{(a_q^2+b_q^2)(a_r^2+b_r^2)}}.$$

No correlation matrix or copula is fitted afterwards. The one-factor form is an assumption: it uses one loading per question instead of a free correlation for each pair.

## Selecting MEVs

For each question, we screen the candidates by correlation with the posterior mean of $Z_t$ from the null model. We fit all single MEVs and all pairs of the screened set. We rank the fits by a BIC that uses $\ln T$ [@schwarz1978]. A likelihood-ratio test against the null model checks that the MEVs add information [@wilks1938]. The test uses the 5 percent critical values 3.84 for one MEV and 5.99 for two.

Four rules keep the selection economic:

1. A sign rule drops a combination when any coefficient has the wrong sign. A keyword table sets the sign. Unemployment, debt and inflation signal stress when they rise. Output, income and asset prices signal stress when they fall.
2. A same-series rule drops a pair that uses two transformations of one series.
3. A correlation rule drops a pair with absolute correlation above 0.8.
4. A diversity rule gives each question a different combination. Among fits within 2 BIC points of the best, we pick the one that overlaps least with other questions. An exact combination serves one question, and a single MEV serves at most three.

A repair loop refits the joint model and bans any combination whose coefficient lands on zero. The next-best candidate then takes its place. The package also offers a block bootstrap of four-quarter blocks that tests the stability of the winners [@kunsch1989]. The experiments do not use it.

## Scenarios

A scenario gives a path of MEV values. We standardise the path with the stored means and standard deviations and compute the transition matrix for each quarter. The central case integrates over $c$ and $e$. A severity overlay fixes $c$ at a quantile $c^{*}$ and integrates over $e$ only. We use $c^{*}=0.84,\,1.28,\,1.64$ and $2.33$, the 80th, 90th, 95th and 99th percentiles of the common factor. These percentiles describe the factor alone. They do not give the probability of a whole scenario, which also depends on the MEV path.

$$P^{(h)}_{q}(c^{*})=\int p_{q}\big(\gamma_q^{\top}x_{q,h}+a_q c^{*}+b_q e\big)\,\varphi(e)\,de. \tag{6}$$

The severity overlay needs no autoregressive dynamics. The analyst supplies the severity directly. We apply each scenario to today's portfolio separately, so one scenario never feeds another.

## Allocating responses to obligors

The most likely next response almost always equals the current one, even under stress. It cannot separate one scenario from another. We therefore allocate responses by rank.

Each obligor $i$ receives a fixed position $v_i\in(0,1)$ within its group of the same question and current response. A risk score sets the position. The default score is the obligor's average scaled response on its other questions. A probability of default or an internal rating can replace it. Let $F_{ij}$ be the cumulative probability of response $j$ under the scenario. The allocated response is

$$\hat y_i=\min\{\,j : F_{ij}\ge v_i\,\}. \tag{7}$$

This rule has two properties. The allocated counts match the model's expected counts up to rounding. A more severe scenario never moves an obligor to a better response. The reason is that $F_{ij}$ falls with severity while $v_i$ stays fixed. The allocated responses then give each obligor's stressed score, probability and grade (Section 1).

# Benchmarks and evaluation

We train on 2015Q1 to 2021Q4, which is 28 quarters. We test on 2022Q1 to 2024Q4, which is 12 quarters and includes a stress episode. Selection and estimation use the training window only. Five models compete:

- **B0** is a pooled, time-invariant transition matrix with 0.5 smoothing.
- **B1** is the common two-stage method. It fits a free factor for each quarter with a standard normal prior. It then regresses the factor on the best two MEVs by least squares. The same sign and same-series rules apply.
- **B2** is the per-question random-effects model of Equation (4), with row thresholds and no common factor.
- **B3** is B2 with one shared threshold set.
- **B4** is the proposed joint model with a common factor, the diversity rule and sign bounds.

Every model integrates its unexplained part when it scores held-out quarters. The quarter likelihood in Equation (3) applies to all models, so the scores are comparable. We report the training BIC and the held-out log-likelihood, the latter as a gain over B0. We also report the root mean squared error (RMSE) of annual downgrade rates by question, in percentage points. Finally, we count the true series that each model finds, out of 13, and the spurious series it adds.

We run the full comparison once on the published sample, which uses seed 2026 and 20 screened candidates. We set this seed before we run any model. We then repeat the comparison for six further seeds with 12 screened candidates, to separate signal from selection noise.

# Results

## Recovery of truth

Table 2 compares the true and the estimated model on the full 40 quarters. The method recovers 9 of the 13 true series. It finds both series in Q1 and Q2, and the single true series in Q3, Q6 and Q8. It finds one of two in Q5 and Q7. In Q4 it finds none and substitutes correlated series, such as retail sales for equity prices. All signs are correct, because the bounds enforce them. The estimated coefficients lie close to the true ones when the series match. Figure 1 shows that the posterior common factor tracks the true factor, with a correlation of 0.90.

: **Table 2.** True and estimated MEVs on the full sample. Coefficients $\gamma$ appear in brackets. Series names drop the prefix "MEV_".

| Q | True MEVs ($\gamma$) | Estimated MEVs ($\hat\gamma$) |
|:--|:--|:--|
| Q1 | GB Unemployment yoy (+0.80); US House prices yoy (−0.50) | GB Unemployment yoy (+0.82); US House prices yoy (−0.46) |
| Q2 | US GDP yoy 4QMA (−0.70); EU Government debt yoy (+0.40) | US GDP yoy 4QMA (−0.73); EU Government debt yoy (+0.36) |
| Q3 | EU Unemployment yoy (+0.80) | EU Unemployment yoy (+0.74) |
| Q4 | GB Equity yoy lag 1 (−0.70); US Policy rate yoy (+0.40) | GB Retail sales yoy 4QMA (−0.40); US CPI yoy (+0.27) |
| Q5 | US Retail sales yoy 4QMA (−0.60); GB CPI yoy (+0.40) | US Retail sales yoy (−0.49); US Real income yoy lag 1 (−0.44) |
| Q6 | EU GDP yoy (−0.80) | EU GDP yoy (−0.60); US GDP yoy lag 1 (−0.18) |
| Q7 | US Unemployment yoy 4QMA (+0.70); EU Exports yoy (−0.40) | US Unemployment yoy 4QMA (+0.69); GB Retail sales yoy (−0.25) |
| Q8 | GB Real income yoy lag 1 (−0.70) | GB Real income yoy lag 1 (−0.62) |

![**Figure 1.** Estimated and true common stress factor by quarter. The estimate is the posterior mean given all responses.](figures/fig1_common_factor.png){width=88%}

The variance shares of Equation (2) differ by question. The MEVs explain 54 to 87 percent of the systematic variance. The common factor explains 6 to 36 percent, and the idiosyncratic term explains the rest. The common factor matters most for Q3, where it carries 36 percent.

## Benchmark comparison

Table 3 reports the run on the published sample. All four macro-driven models beat B0 on held-out likelihood. B3 gains least, because its shared thresholds fit the rows poorly. B1 has the highest held-out likelihood and the lowest test error. B4 has the lowest training BIC, 40,049 against 40,071 for B2 and 40,114 for B1.

: **Table 3.** Benchmark comparison on the published sample. Training window 2015Q1–2021Q4, test window 2022Q1–2024Q4. The test gain is the held-out log-likelihood minus that of B0. RMSE is in percentage points. "Found" counts true series among 13.

| Model | Parameters | Train BIC | Test gain vs B0 | Test RMSE | Found | Spurious |
|:--|--:|--:|--:|--:|--:|--:|
| B0 pooled matrix | 78 | 43,123 | 0 | 6.41 | 0 | 0 |
| B1 two-stage | 110 | 40,114 | 1,202 | 5.62 | 8 | 8 |
| B2 per-question RE | 100 | 40,071 | 1,074 | 9.01 | 6 | 8 |
| B3 shared thresholds | 64 | 43,042 | 333 | 9.03 | 6 | 8 |
| B4 joint (proposed) | 108 | 40,049 | 1,063 | 8.66 | 6 | 8 |

B2 and B4 have a high test error. Figure 2 shows that B4 over-predicts the 2023 peak in downgrades. Its selected MEVs overshoot in that episode, whereas B1 stays closer to the data.

![**Figure 2.** Pooled quarterly downgrade rate, observed and expected under B0, B1 and B4. The grey band marks the test window.](figures/fig2_downgrade_fit.png){width=88%}

One run cannot separate method from selection noise. Table 4 therefore averages six further seeds. The ranking is stable. B1, B2 and B4 sit within one standard deviation of each other in held-out likelihood. B4 beats B1 in only one of six seeds. B4 has the lowest mean training BIC. We conclude that the joint model does not improve held-out accuracy on these data. Its value lies in the added structure. That structure is a common factor with severity overlays, a diversity rule and monotone allocation.

: **Table 4.** Benchmark comparison over six further seeds. Cells show the mean, with the standard deviation in brackets. The seeds are 101 to 106, with 12 screened candidates.

| Model | Train BIC | Test gain vs B0 | Test RMSE | Found | Spurious |
|:--|--:|--:|--:|--:|--:|
| B0 pooled matrix | 46,200 | 0 | 5.19 (0.76) | 0.0 | 0.0 |
| B1 two-stage | 43,069 | 876 (223) | 4.64 (0.68) | 6.3 | 9.5 |
| B2 per-question RE | 43,032 | 842 (248) | 4.94 (1.36) | 6.5 | 6.8 |
| B3 shared thresholds | 46,145 | 93 (207) | 5.51 (1.61) | 6.8 | 6.7 |
| B4 joint (proposed) | 42,975 | 809 (251) | 4.68 (1.48) | 6.5 | 7.0 |

Two findings are robust. Row-specific thresholds matter, because B3 loses almost all the gain. The random-effects form also reduces spurious series relative to the two-stage fit (6.8 and 7.0 against 9.5).

## Allocation check

Table 5 tests the allocation on the test quarters. For each quarter we allocate responses from the lagged responses and the realised MEVs. We then compare them with the realised responses. The risk score ranks future downgraders better than a random order. The area under the ROC curve (AUC) is 0.56 on the published sample. Over six seeds it is 0.57, against 0.50 for random order. The precision of allocated downgrades rises from 0.15 to 0.21 over six seeds.

The allocated downgrade count exceeds the actual count on the published sample (2,714 against 1,948). This gap follows from the 2023 over-prediction in Figure 2. The allocation inherits the probabilities and adds no error of its own.

: **Table 5.** Allocation check on the test quarters. Precision is the share of allocated downgrades that downgrade in fact. The base rate is the downgrade rate among obligors that can downgrade.

| Ranking | Sample | AUC | Precision | Base rate |
|:--|:--|--:|--:|--:|
| Risk score | Published sample | 0.558 | 0.246 | 0.153 |
| Random order | Published sample | 0.510 | 0.205 | 0.153 |
| Risk score | Six seeds, mean | 0.570 | 0.207 | 0.119 |
| Random order | Six seeds, mean | 0.496 | 0.152 | 0.119 |

# Robustness and sensitivity experiments

## Design

The benchmark results rest on one data-generating process. We now change that process in four directions. Table 6 lists the experiments and their purpose. A new generator, `simulate_panel_flex`, switches each feature on its own. We change one feature at a time.

: **Table 6.** Robustness experiments. Each experiment changes one feature of the data-generating process.

| Experiment | Settings | Purpose |
|:--|:--|:--|
| 1. Vary migration frequency from 5% to 20% | 5%, 10%, 20% of records change response | Test sparse-data performance |
| 2. Generate data under a different process | Persistent common factor; tail-amplified MEV effects; two independent factor groups | Test robustness to model misspecification |
| 3. Vary sample size and history length | 25, 100, 400 obligors; 16, 24, 52 training quarters | Establish minimum data requirements |
| 4. Change factor dependence and noise structure | Common loadings × 0, 2, 3; idiosyncratic sd × 0.5, 2; heavy-tailed shocks | Test sensitivity to underlying assumptions |

Every setting uses the 8 questions of Section 3. The test window has 12 quarters and holds a stress episode. We fit B0, B1, B2 and B4 on the training window only. We repeat each setting for three seeds and report means. The reference setting has 200 obligors per question and 28 training quarters. It migrates 16 percent of records, because the new generator draws a new random stream. Each fit screens 7 candidates per question, to keep the run time low. We report the test gain over B0 per 1,000 records, so that settings with different obligor counts compare directly. We also report the annual RMSE in percentage points and the true series that B4 finds, out of 13. A last column gives the mean estimated loading $\hat a$.

## Migration frequency

Tables 7 and 8 and Figure 4 give the results. Rarer migrations reduce the information in every record. The gain of B1 over B0 falls from 58.5 per 1,000 records at 20 percent migration. It reaches 17.5 at 5 percent. B4 follows the same path, from 56.5 to 16.1. Both models still beat B0 at every frequency. The gap between B4 and B1 stays between −1.5 and −2.0, so the ranking does not change. The share of true series that B4 finds does not fall at 5 percent. It finds 6.7 of 13, against 6.0 in the reference. The annual RMSE falls with migration because the rates themselves are lower.

## Other data-generating processes

A persistent common factor does not hurt. The gap between B4 and B1 is −0.8, and B4 has the lower RMSE (3.42 against 3.61). The model treats quarters as independent, so it ignores the persistence but does not need it to fit. Tail-amplified MEV effects also leave the ranking intact, with a gap of −0.3. Both models gain about 102 per 1,000 records, twice the reference gain.

Two independent factor groups break the one-factor assumption. The estimated factor tracks the first group with a correlation of only 0.58. The mean loading falls from 0.34 to 0.19. The gap widens to −2.4, and B4 has the higher RMSE (4.82 against 4.36). The one-factor form averages two unrelated sources of dependence.

## Sample size and history length

Scarce data hurt the joint model most. With 25 obligors per question, B4 gains only 5.7 per 1,000 records. B1 gains 17.5, so the gap is −11.8. B4 also fails to beat B0 in one of the three runs. With 100 obligors the gap shrinks to −2.9, and with 400 it is −2.2. History length behaves the same way. With 16 training quarters the gap is −7.0 (SD 7.6). With 24 quarters it is −2.0, and with 52 quarters it is 0.0. A longer history also helps selection. At 52 quarters B4 finds 10.0 of 13 true series, against 6.0 at 28. It adds 2.7 spurious series, against 7.7.

The joint model needs about 100 obligors per question and 24 quarters to stay close to the two-stage benchmark. Below that, the extra loadings $a_q$ and $b_q$ have too little data. With three seeds per setting, we read these thresholds as rough guides. The gain per record does not rise steadily with history length, and three seeds do not resolve why.

## Factor dependence and noise

Without common dependence, the joint model finds none. At a loading multiplier of 0, the mean estimated loading is 0.09 and the factor correlation is near zero. The gap to B1 is −1.6, which is the price of the unused factor. At the reference loadings, the mean estimate is 0.34 against a true mean of 0.33. At a multiplier of 2, it is 0.60 against 0.66. At a multiplier of 3, it is 0.75 against 0.99, so strong dependence is under-estimated.

Strong dependence also crowds out the MEV signal. B4 finds fewer true series: 6.0 at the reference, 4.7 at multiplier 2 and 2.3 at multiplier 3. Spurious series rise to 7.3 and 9.0. Annual RMSE at a multiplier of 3 is 6.54 for B4 and 5.50 for B1. Doubling the question-specific noise lowers the factor correlation from 0.90 to 0.70. The gap stays at −0.4. Heavy-tailed shocks also leave the gap at −0.4, and B4 has the lower RMSE (4.51 against 5.21).

## Summary of the experiments

The ranking from Section 6 holds in all 19 settings. B4 beats B0 in 56 of 57 runs. B4 beats B1 on held-out likelihood in 11 of 57 runs, and never on the mean of a setting. The mean gap stays within three gain units per 1,000 records, except with 25 obligors or 16 quarters. B4 has the lower mean RMSE in 6 of 19 settings. The joint model breaks down only when data are scarce or when the dependence is not one-factor. The experiments confirm that the case for B4 rests on structure, not on accuracy.

: **Table 7.** Experiments 1 and 2. Gains are held-out log-likelihood minus that of B0, per 1,000 records, averaged over three seeds. Migration is the share of records that change response. RMSE is in percentage points. "Found" and "Spurious" count true and spurious series for B4. Factor correlation is the correlation of the estimated common factor with the true factor in the training window.

| Setting | Migration | B1 gain | B4 gain | B4 − B1 (SD) | RMSE B1 / B4 | Found | Spurious | Factor corr. | Mean $\hat a$ |
|:----------------------------------|----:|----:|----:|-------:|---------:|----:|-----:|-----:|----:|
| Reference (200 obligors, 28 quarters) | 16% | 52.0 | 50.2 | -1.8 (1.7) | 3.88 / 3.97 | 6.0 | 7.7 | 0.90 | 0.34 |
| Migration 5% | 5% | 17.5 | 16.1 | -1.5 (2.5) | 1.55 / 1.49 | 6.7 | 6.3 | 0.89 | 0.30 |
| Migration 10% | 10% | 35.5 | 33.6 | -2.0 (2.4) | 2.67 / 2.84 | 7.0 | 6.7 | 0.89 | 0.33 |
| Migration 20% | 20% | 58.5 | 56.5 | -2.0 (0.4) | 5.14 / 5.33 | 6.0 | 7.0 | 0.89 | 0.33 |
| Persistent common factor (AR1, 0.7) | 16% | 49.6 | 48.8 | -0.8 (1.7) | 3.61 / 3.42 | 6.7 | 7.0 | 0.85 | 0.24 |
| Tail-amplified MEV effects | 18% | 102.3 | 102.0 | -0.3 (4.2) | 5.66 / 5.77 | 8.0 | 4.7 | 0.93 | 0.36 |
| Two independent factor groups | 16% | 51.1 | 48.7 | -2.4 (1.3) | 4.36 / 4.82 | 7.0 | 6.0 | 0.58 | 0.19 |

: **Table 8.** Experiments 3 and 4. Notation as in Table 7. The loading multiplier scales every common-factor loading $a_q$.

| Setting | Migration | B1 gain | B4 gain | B4 − B1 (SD) | RMSE B1 / B4 | Found | Spurious | Factor corr. | Mean $\hat a$ |
|:----------------------------------|----:|----:|----:|-------:|---------:|----:|-----:|-----:|----:|
| 25 obligors | 15% | 17.5 | 5.7 | -11.8 (3.8) | 4.52 / 5.24 | 7.3 | 5.3 | 0.67 | 0.22 |
| 100 obligors | 15% | 35.6 | 32.8 | -2.9 (4.3) | 4.38 / 4.76 | 6.3 | 5.7 | 0.76 | 0.31 |
| 400 obligors | 16% | 47.8 | 45.6 | -2.2 (3.4) | 3.82 / 4.02 | 7.0 | 5.7 | 0.90 | 0.25 |
| 16 training quarters | 15% | 38.7 | 31.7 | -7.0 (7.6) | 4.90 / 5.28 | 5.7 | 6.7 | 0.83 | 0.26 |
| 24 training quarters | 15% | 53.1 | 51.2 | -2.0 (3.0) | 3.43 / 3.36 | 7.3 | 5.0 | 0.83 | 0.27 |
| 52 training quarters | 15% | 38.8 | 38.9 | +0.0 (0.4) | 2.17 / 2.37 | 10.0 | 2.7 | 0.91 | 0.31 |
| Common loadings × 0 | 15% | 46.2 | 44.5 | -1.6 (0.9) | 3.34 / 3.27 | 8.7 | 4.3 | -0.02 | 0.09 |
| Common loadings × 2 | 17% | 75.4 | 73.9 | -1.5 (4.7) | 4.83 / 5.09 | 4.7 | 7.3 | 0.94 | 0.60 |
| Common loadings × 3 | 19% | 114.0 | 113.2 | -0.9 (2.3) | 5.50 / 6.54 | 2.3 | 9.0 | 0.95 | 0.75 |
| Idiosyncratic sd × 0.5 | 16% | 48.2 | 46.9 | -1.3 (1.2) | 3.32 / 3.23 | 7.3 | 6.0 | 0.93 | 0.35 |
| Idiosyncratic sd × 2 | 17% | 66.3 | 65.9 | -0.4 (0.4) | 4.56 / 4.67 | 5.7 | 6.0 | 0.70 | 0.34 |
| Heavy-tailed shocks (t, 4 df) | 16% | 43.0 | 42.6 | -0.4 (0.1) | 5.21 / 4.51 | 6.3 | 6.3 | 0.88 | 0.34 |

![**Figure 4.** Held-out gain over B0 per 1,000 records (panels a to e), with one standard deviation across seeds. Panel f shows the gap between B4 and B1 in every setting.](figures/fig4_experiments.png){width=100%}


# Scenario analysis

We fit the joint model on all 40 quarters and project six quarters. Each scenario moves every selected MEV by a multiple of its standard deviation in the stress direction. The shock builds over three quarters and then holds. Table 9 lists the four scenarios.

Figure 5 shows the expected downgrade rate of today's portfolio under each scenario. The rate rises in the first three quarters and then plateaus, which mirrors the shock path. The ordering is clean. Table 9 gives the fourth-quarter result and shows that allocated downgrades match the expected rates. The allocation is monotone in severity, and the code asserts this for every obligor.

: **Table 9.** Scenarios and fourth-quarter results for today's portfolio of 1,600 obligor-questions. The shock is in standard deviations of each MEV. The overlay fixes the common factor.

| Scenario | MEV shock | Common factor | Expected downgrades | Allocated downgrades | Allocated upgrades |
|:--|--:|--:|--:|--:|--:|
| Baseline | 0 | integrated | 5.6% | 5.7% | 8.1% |
| Adverse | 1 | 0.84 | 14.7% | 14.7% | 2.8% |
| Severe | 2 | 1.28 | 28.9% | 28.9% | 1.1% |
| Extreme | 3 | 1.64 | 42.9% | 42.9% | 0.3% |

Questions react differently. Q1 reaches a downgrade rate of 52 percent under the severe scenario, whereas Q6 reaches 16 percent. The different MEV loadings cause this spread. The scenarios shock every selected MEV at once and add the common overlay. The severe and extreme rates exceed any quarterly downgrade rate in the sample history. We therefore read the scenarios as illustrations and assign them no return periods.

![**Figure 5.** Expected downgrade rate of today's portfolio by scenario and quarter. Each quarter applies to today's portfolio separately.](figures/fig3_scenarios.png){width=88%}

# Limitations

The study has nine limits. First, we simulate the data from a model close to the fitted one, which favours the method. Obligor frailty adds only mild misspecification. Section 7.3 tests three other processes, but all remain simulations. Second, the test window holds one stress episode, so the test error rests on few independent events. Third, selection from 132 candidates on 28 quarters is noisy. The method finds about half of the true series and adds spurious ones, and so do the benchmarks. Fourth, the sign table is a modelling choice. Policy rates can fall in a stress, and the analyst should set that sign deliberately. Fifth, 30 nodes suffice for our sample. Portfolios with thousands of obligors per quarter need a check with more nodes. The same holds for a large $\sigma$. Adaptive quadrature is an alternative [@liu1994]. Sixth, we do not calibrate the MEV shocks and the common overlay jointly. Seventh, the experiments stop at responses. They do not test the score, the logistic mapping or the grades. Eighth, estimation is not fully joint. We fix the thresholds first and select MEVs question by question, then refit the loadings and effects together. Ninth, the experiments use three seeds per setting and change one feature at a time. They resolve only large differences and no combinations of features.

# Conclusion

We estimate macroeconomic effects and dependence between qualitative questions in one likelihood. A common factor carries the dependence and the severity overlays, so no separate dependence model is needed. A monotone allocation rule gives each obligor responses, which roll up to a score, probability and grade. On simulated data, the joint model has the lowest training BIC. It does not improve held-out likelihood over the two-stage or per-question benchmarks. It adds a bottom-up scenario structure that those benchmarks lack. Robustness experiments keep this ranking. The joint model loses ground below about 100 obligors per question or 24 quarters. It also loses ground when the dependence has more than one factor. Future work should estimate the thresholds jointly, publish tests on real portfolios and add dynamic factors.

# Code and data availability

The code, the ten-year sample data and the scripts that produce every table and figure are at **[GitHub URL to be inserted before submission]**. The README lists the commands. The code uses NumPy, SciPy, pandas and Matplotlib [@harris2020; @virtanen2020; @mckinney2010; @hunter2007]. The data are simulated, and no confidential data appear in the repository.

# References {-}

::: {#refs}
:::
