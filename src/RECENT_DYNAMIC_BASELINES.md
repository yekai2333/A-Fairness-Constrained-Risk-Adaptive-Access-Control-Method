# Literature access-control baselines

This project evaluates access-control papers on CASAS, UNSW-NB15, and LANL
through a common seven-indicator request representation. The original papers
use application-specific medical records, security labels, or obligation
services which are absent from these datasets. The implementations are
therefore transparent dataset-independent adaptations, not claims of exact
author-code reproduction.

## DR-TBAC adapted (2025)

Source: Wang et al., *Zero-trust based dynamic access control for cloud
computing*, Cybersecurity 8, 12 (2025).

Preserved components:

- continuously updated user trust;
- the five-part state concept containing trust, request error, resource
  sensitivity, security-event frequency, and behavioral history;
- an offline neural action-value model;
- three actions that lower, hold, or raise a trust threshold;
- a reward combining current trust and positive/negative system feedback;
- dynamic authorization based on current trust and the learned threshold.

Adaptation:

- the OpenStack token stream required by the original CLSTM/Bi-LSTM module is
  absent from CASAS, UNSW-NB15, and LANL;
- the common risk indicators construct the five-dimensional state, and
  chronological exponentially weighted history supplies continuous trust;
- the offline Q-network is trained from training-split outcomes only, with
  correct authorization receiving positive feedback and incorrect
  authorization receiving negative feedback;
- at most 50,000 training states are sampled before expanding the three action
  candidates, keeping the neural Q fit tractable;
- the dynamic trust gap is exposed as a continuous score for the common
  validation-only low/medium/high threshold protocol.

This implementation preserves the paper's trust-state, neural Q-policy,
three-action dynamic threshold, and reward mechanisms. It does not claim to
reproduce the paper's OpenStack-specific natural-language log embedding.

## SC-RBAC adapted (2023)

Source: Jiang et al., *An access control model for medical big data based on
clustering and risk*, Information Sciences 621 (2023), 691-707.

Preserved components:

- user-history profiles;
- spectral clustering into low- and high-risk user types;
- entropy-based excess-access risk;
- a risk threshold used for access decisions.

Adaptation:

- medical department and diagnosis-purpose matrices are unavailable;
- each user is represented by the mean of the seven normalized indicators;
- event profiles are assigned to the learned spectral-cluster centers;
- indicator risk, entropy excess, and cluster risk form the continuous score;
- spectral fitting is capped at a deterministic sample of 2,000 profiles to
  avoid quadratic memory growth on UNSW-NB15, where mapped request identities
  are nearly unique.

## IFT-AC adapted (2024)

Source: Jiang et al., *An electronic medical record access control model based
on intuitionistic fuzzy trust*, Information Sciences 658 (2024), 120054.

Preserved components:

- reliability, unreliability, and uncertainty representation;
- Yager-style intuitionistic fuzzy complement;
- recent-history weighted trust aggregation;
- symmetric relative-entropy distances;
- four adaptive trust levels;
- trust level mapped to access severity.

Adaptation:

- EMR topic similarity and physician-diagnosis relevance are unavailable;
- reliability is `1 - mean(normalized risk indicators)`;
- per-user intuitionistic trust is updated chronologically;
- relative-entropy agglomerative clustering learns four trust centers;
- direct intuitionistic risk and learned trust-level risk form a continuous
  score;
- a deterministic 2,000-profile cap keeps pairwise relative-entropy clustering
  tractable.

## Common evaluation protocol

All three methods:

1. are fitted only on the training split;
2. select low/medium/high thresholds only on the validation split;
3. use the same security-oriented validation FNR constraint as the other
   risk-identification baselines;
4. are evaluated without test-label access;
5. output the common `low/medium/high` labels and
   `permit/restrict/deny` actions.
