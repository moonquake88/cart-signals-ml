# Slide 5 · Validation and model design

**Speaker:** Person 2, first part of slide 5  
**Length:** 140 words, about 75–90 seconds at 100–120 words per minute.

We used the same stratified split as the data preparation team. Eighty percent of the sessions went into training, and twenty percent were held out for the final test. Within the training set, every model used the same five folds. In each round, we fitted the preprocessing and any feature screening on four folds, then scored the model on the fifth.

We ranked settings by mean average precision because purchases were uncommon. The baseline assigned every session the purchase rate from the fitting fold. Then we compared unpenalized logistic regression with ridge, which shrinks coefficients, and lasso, which can set coefficients to zero. For screened ridge, lasso selected the inputs and ridge refitted on those inputs. We tuned both penalties jointly.

With that comparison in place, I’ll hand over to our teammate to explain how we tuned the random forest.
