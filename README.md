# Genetic algorithm feature selection for soil quality classification

Code and results for the paper *GA-Based Feature Selection for Soil Quality Classification Using Soil and Climate Variables*, Engineering for Smart Agriculture 1(1), 25-29, 2026. [doi:10.69882/adba.esa.2026072](https://doi.org/10.69882/adba.esa.2026072)

A genetic algorithm searches for a small set of soil and climate variables. A class-balanced logistic regression then does the classification. The question is how many of the ten variables the classifier really needs.

## Result

The search kept two variables, `Irrigation_Available` and `Soil_Nitrogen`. Scores on the hold-out test set:

| Metric | All 10 variables | 2 selected variables |
| --- | --- | --- |
| Accuracy | 0.686 | 0.658 |
| Balanced accuracy | 0.795 | 0.816 |
| Precision | 0.175 | 0.172 |
| Recall | 0.923 | 1.000 |
| F1 | 0.294 | 0.293 |

Two variables do about as well as ten. Precision is low in both cases: only about one in six positive predictions is right. The dataset is synthetic (10,000 rows, 7.1% positive), so the result says something about the method and nothing about real soil.

## How it works

Each candidate is a string of ten bits, one per variable. The search uses tournament selection (size 3), one-point crossover (0.85), bit-flip mutation (0.10), two elites, a population of 24 and 20 generations. Fitness is `0.65 * F1 + 0.25 * balanced accuracy + 0.10 * sparsity bonus`, measured with 4-fold cross-validation on the training part.

## Run it

    git clone https://github.com/arsaylik/genetikalg
    cd genetikalg
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python main.py

Population size, generations, mutation rate and crossover rate can be changed, for example `python main.py --generations 25 --mutation-rate 0.08`. The figures and the summary go to `outputs/`.

`streamlit run streamlit_app.py` opens a step-by-step presentation of the search. The presentation, the figure labels and the code comments are in Turkish.

## Data

[Soil-climate-data](https://www.kaggle.com/datasets/rajeev86/soil-climate-data) by Rajeev on Kaggle. Check its licence there before you reuse the file.
