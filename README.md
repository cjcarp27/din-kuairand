# Deep Interest Network on KuaiRand

With this project, our team aimed to better understand recommender systems and the information they are able to learn. The inspiration came from the book *How to See Like a Machine* by Trevor Paglen. In it, he expands on the idea of operational images by describing how images now "activate" people to do things. Specifically, Paglen points to how algorithmic feeds measure user behavior to continuously optimize their visual output for whatever successfully activates the attention of a user. Hence, we decided to model our project on existing research in this space.

In 2017 the Deep Interest Network (DIN) was proposed by researchers at Alibaba as an effective model for predicting the click-through rate (CTR) of a candidate ad, given a user's history of behavior, their profile, and the content of the ad. Rather than predicting for a candidate ad, our research focused on predicting user engagement with a candidate item. We use the KuaiRand dataset for this task, a public sequential recommendation dataset sourced from Kuaishou, an app with an algorithmic feed similar in form to TikTok or Instagram Reels. Each row in the dataset is a video shown to one user at one moment, which is defined as an impression. For each candidate item the user sees, our model predicts their engagement as four binary outcomes: quick skip (left within 3 seconds), long view (18 seconds or more), completion, and like. The behavior history of a user at a given impression is the sequence of videos previously shown to that user, combined with how the user responded to each video. We define this to be feedback-aware history.

## The model

![The network: Deep Interest Network with four outputs](figures/method3_model.png)

The candidate video and every history item share the same embeddings. An activation unit scores each history item against the candidate, the history is pooled with those scores as weights, and a fully connected network produces the four predictions. We compare three variants that differ only in the history branch (DIN attention, plain sum pooling, no history) and a LightGBM baseline.

## Results

Test AUC and GAUC (AUC computed per user, then averaged with each user weighted by their number of impressions). Train: 8–28 April 2022, validation: 29 April–1 May, test: 2–8 May.

![Results table](figures/table_results.png)

- **Feedback-aware history is the main effect.** It adds about 0.02 AUC and 0.03–0.04 GAUC over a model without history. The original DIN history (the user's last 50 long views, with no feedback) does not help at all.
- **Attention adds a smaller, consistent gain** of 0.002–0.004 AUC over sum pooling on the same history.
- **The ordering is the same on the 27K dataset**, and a parameter search (`figures/table_search.png`) changed little: only the learning rate mattered.

## What the embeddings learn

![t-SNE of video embeddings](figures/fig6_embeddings.png)

A t-SNE projection of the learned video vectors, as in Figure 6 of the DIN paper. Shape is the video's category; colour is the predicted long-view probability for one user. Videos group by category without being told to, and the predicted interest varies both between and within the groups. `figures/fig6_embeddings_10_users_long_view.png` shows the same videos scored for ten different users.

## Reproducing

Requires Python 3.12. A CUDA GPU is used when one is available; without one everything runs on the CPU, only slower (a 1K epoch took about 11 minutes on our workstation CPU). The 1K dataset needs about 15 GB of disk; the 27K models need about 30 GB of memory each.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Data: KuaiRand-1K and the supplementary video categories
wget https://zenodo.org/records/10439422/files/KuaiRand-1K.tar.gz && tar -xzf KuaiRand-1K.tar.gz
mkdir -p data/supplement
wget -P data/supplement https://zenodo.org/records/18159199/files/kuairand_video_categories.csv

# 2. Build the impression table, then check the pipeline
python -m src.prepare --name 1kr
pytest tests

# 3. Train every model in the table (3 seeds each), then print mean ± std
bash scripts/reproduce_1k.sh
python -m src.summarize fb_all        # or reg_drop50, tuned, lgbm

# 4. Figures and tables -> figures/
python -m src.method_figures split example model metrics results table
python -m src.figures fig3 fig5 fig6 fig6users
```

A single model: `python -m src.train --data 1kr --history din --history-label all --rich-history --id-dropout 0.5 --epochs 2` (`--history sum` or `none` for the other variants).

Optional: `bash scripts/search.sh` runs the parameter search (then `python -m src.method_figures search search_table`), and `bash scripts/reproduce_27k.sh` trains the 27K models after downloading KuaiRand-27K from [kuairand.com](https://kuairand.com) and running `python -m src.prepare --raw KuaiRand-27K/data --name 27k`.

## Layout

| Path | Contents |
|---|---|
| `src/prepare.py`, `src/data.py` | raw CSVs to impressions; history and batches |
| `src/model.py`, `src/train.py` | the network and its training loop |
| `src/baseline.py` | LightGBM baseline |
| `src/metrics.py`, `src/summarize.py`, `src/eval_random.py` | AUC, GAUC, summaries over seeds, random-exposure test set |
| `src/figures.py`, `src/method_figures.py` | all figures and tables |
| `scripts/` | the exact runs behind the results |

## References

- Zhou et al., *Deep Interest Network for Click-Through Rate Prediction*, KDD 2018.
- Gao et al., *KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos*, CIKM 2022.

## Acknowledgements

- The code in this repository was written with [Claude Code](https://claude.com/claude-code), Anthropic's coding assistant, under the direction of our team.
- The model is based on the Deep Interest Network paper and the code released by its authors ([zhougr1/DeepInterestNetwork](https://github.com/zhougr1/DeepInterestNetwork), and the DIN model in [mouna99/dien](https://github.com/mouna99/dien)). Ours is a PyTorch re-implementation adapted to KuaiRand, with four outputs and the feedback-aware history added.
