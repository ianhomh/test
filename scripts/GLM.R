# ============================================================
# PHASE 3: LOGISTIC REGRESSION (GLM)
# ============================================================

# 3.1 Load packages and datasets
library(tidyverse)
library(car)
library(pROC)
library(yardstick)
library(broom)

set.seed(123)

train <- readRDS("data/processed/train.rds")
test <- readRDS("data/processed/test.rds")

train$churn <- factor(train$churn, levels = c("No", "Yes"))
test$churn <- factor(test$churn, levels = c("No", "Yes"))

predictors <- c(
  "call_failure",
  "complains",
  "subscription_length",
  "charge_amount",
  "seconds_of_use",
  "frequency_of_use",
  "frequency_of_sms",
  "distinct_called_numbers",
  "age_group",
  "tariff_plan",
  "status",
  "customer_value"
)

glm_formula <- reformulate(predictors, response = "churn")

# 3.2 Baseline model

glm_null <- glm(
  churn ~ 1,
  data = train,
  family = binomial(link = "logit")
)

summary(glm_null)

# 3.3 Full logistic regression model

glm_full <- glm(
  glm_formula,
  data = train,
  family = binomial(link = "logit")
)

summary(glm_full)

# Likelihood ratio test
anova(glm_null, glm_full, test = "Chisq")

# 3.4 Coefficients and odds ratios

glm_coefficients <- tidy(
  glm_full,
  conf.int = TRUE,
  exponentiate = TRUE
)

glm_coefficients

glm_coefficients %>%
  filter(term != "(Intercept)") %>%
  ggplot(aes(
    x = reorder(term, estimate),
    y = estimate
  )) +
  geom_point(colour = "steelblue", size = 3) +
  geom_errorbar(
    aes(ymin = conf.low, ymax = conf.high),
    width = 0.2
  ) +
  geom_hline(
    yintercept = 1,
    linetype = "dashed",
    colour = "red"
  ) +
  scale_y_log10() +
  coord_flip() +
  labs(
    title = "Logistic Regression Odds Ratios",
    x = "Predictor",
    y = "Odds Ratio (95% CI)"
  ) +
  theme_minimal()

# 3.5 Multicollinearity

vif_results <- vif(glm_full)

vif_results

# Adjusted GVIF for categorical predictors
if (is.matrix(vif_results)) {
  print(vif_results[, "GVIF^(1/(2*Df))"])
}

# 3.6 Variable selection

# Backward selection using AIC
glm_backward <- step(
  glm_full,
  direction = "backward",
  trace = 0
)

# Forward selection using AIC
glm_forward <- step(
  glm_null,
  scope = list(
    lower = formula(glm_null),
    upper = glm_formula
  ),
  direction = "forward",
  trace = 0
)

# Both-direction selection using AIC
glm_both <- step(
  glm_full,
  scope = list(
    lower = formula(glm_null),
    upper = glm_formula
  ),
  direction = "both",
  trace = 0
)

summary(glm_backward)
summary(glm_forward)
summary(glm_both)

# Compare AIC and BIC
AIC(glm_null, glm_full, glm_backward, glm_forward, glm_both)

BIC(glm_null, glm_full, glm_backward, glm_forward, glm_both)

# Likelihood ratio tests
drop1(glm_full, test = "Chisq")

if (length(coef(glm_backward)) < length(coef(glm_full))) {
  print(anova(glm_backward, glm_full, test = "Chisq"))
}

# Selected predictors
formula(glm_backward)
formula(glm_forward)
formula(glm_both)

# 3.7 Grouped 5-fold cross-validation

set.seed(123)

# Reconstruct profile identifiers if not retained in Phase 2
if (!"profile" %in% names(train)) {
  train$profile <- do.call(
    paste, c(train[predictors], sep = "|")
  )
}

if (!"profile" %in% names(test)) {
  test$profile <- do.call(
    paste, c(test[predictors], sep = "|")
  )
}

stopifnot(length(intersect(train$profile, test$profile)) == 0)

# Stratify profile groups by churn composition
k <- 5

fold_groups <- train %>%
  group_by(profile) %>%
  summarise(
    n = n(),
    churn_count = sum(churn == "Yes"),
    .groups = "drop"
  ) %>%
  mutate(
    strata = case_when(
      churn_count == 0 ~ "No",
      churn_count == n ~ "Yes",
      TRUE ~ "Mixed"
    )
  ) %>%
  group_by(strata) %>%
  mutate(
    fold = sample(rep(seq_len(k), length.out = n()))
  ) %>%
  ungroup()

train_cv <- train %>%
  left_join(
    fold_groups %>% select(profile, fold),
    by = "profile"
  )

# Check fold distributions
table(train_cv$fold, train_cv$churn)

# Evaluation function

evaluate_model <- function(actual, probability, threshold = 0.5) {
  
  predicted <- factor(
    ifelse(probability >= threshold, "Yes", "No"),
    levels = c("No", "Yes")
  )
  
  tibble(
    ROC_AUC = roc_auc_vec(
      actual, probability, event_level = "second"
    ),
    PR_AUC = pr_auc_vec(
      actual, probability, event_level = "second"
    ),
    Accuracy = accuracy_vec(actual, predicted),
    Sensitivity = sens_vec(
      actual, predicted, event_level = "second"
    ),
    Specificity = spec_vec(
      actual, predicted, event_level = "second"
    ),
    Precision = precision_vec(
      actual, predicted, event_level = "second"
    ),
    F1 = f_meas_vec(
      actual, predicted, event_level = "second"
    ),
    Brier = mean(
      (as.numeric(actual == "Yes") - probability)^2
    )
  )
}

# Fit candidate models within each fold

cv_predictions <- vector("list", k)

for (i in seq_len(k)) {
  
  cv_train <- train_cv %>% filter(fold != i)
  cv_valid <- train_cv %>% filter(fold == i)
  
  cv_null <- glm(
    churn ~ 1,
    data = cv_train,
    family = binomial
  )
  
  cv_full <- glm(
    glm_formula,
    data = cv_train,
    family = binomial
  )
  
  cv_backward <- step(
    cv_full,
    direction = "backward",
    trace = 0
  )
  
  cv_forward <- step(
    cv_null,
    scope = list(
      lower = churn ~ 1,
      upper = glm_formula
    ),
    direction = "forward",
    trace = 0
  )
  
  cv_both <- step(
    cv_full,
    scope = list(
      lower = churn ~ 1,
      upper = glm_formula
    ),
    direction = "both",
    trace = 0
  )
  
  cv_models <- list(
    Full = cv_full,
    Backward = cv_backward,
    Forward = cv_forward,
    Both = cv_both
  )
  
  cv_predictions[[i]] <- imap_dfr(
    cv_models,
    function(model, model_name) {
      tibble(
        Fold = i,
        Model = model_name,
        Actual = cv_valid$churn,
        Probability = predict(
          model,
          newdata = cv_valid,
          type = "response"
        )
      )
    }
  )
}

cv_predictions <- bind_rows(cv_predictions)

# Calculate performance for each fold

cv_results <- cv_predictions %>%
  group_by(Model, Fold) %>%
  group_modify(
    ~ evaluate_model(.x$Actual, .x$Probability)
  ) %>%
  ungroup()

cv_results

# Mean cross-validation performance

cv_summary <- cv_results %>%
  group_by(Model) %>%
  summarise(
    across(
      where(is.numeric) & !all_of("Fold"),
      list(
        Mean = ~ mean(.x, na.rm = TRUE),
        SD = ~ sd(.x, na.rm = TRUE)
      )
    ),
    .groups = "drop"
  ) %>%
  arrange(desc(ROC_AUC_Mean))

cv_summary

# Cross-validation ROC-AUC comparison

ggplot(
  cv_results,
  aes(x = Model, y = ROC_AUC, fill = Model)
) +
  geom_boxplot(alpha = 0.7) +
  geom_jitter(width = 0.1, size = 2) +
  labs(
    title = "Grouped 5-Fold Cross-Validation",
    x = "Logistic Regression Model",
    y = "ROC-AUC"
  ) +
  theme_minimal() +
  theme(legend.position = "none")

# 3.8 Final model selection

glm_models <- list(
  Full = glm_full,
  Backward = glm_backward,
  Forward = glm_forward,
  Both = glm_both
)

best_glm_name <- cv_summary$Model[1]

glm_final <- glm_models[[best_glm_name]]

best_glm_name
formula(glm_final)
summary(glm_final)

# Final model odds ratios

final_odds_ratios <- tidy(
  glm_final,
  conf.int = TRUE,
  exponentiate = TRUE
)

final_odds_ratios

# 3.9 Classification threshold selection

# Use out-of-fold predictions only
# Select threshold by maximising F1-score

glm_oof <- cv_predictions %>%
  filter(Model == best_glm_name)

thresholds <- seq(0.01, 0.99, by = 0.01)

threshold_results <- map_dfr(
  thresholds,
  function(t) {
    
    predicted <- factor(
      ifelse(glm_oof$Probability >= t, "Yes", "No"),
      levels = c("No", "Yes")
    )
    
    tibble(
      Threshold = t,
      Sensitivity = sens_vec(
        glm_oof$Actual,
        predicted,
        event_level = "second"
      ),
      Specificity = spec_vec(
        glm_oof$Actual,
        predicted,
        event_level = "second"
      ),
      Precision = precision_vec(
        glm_oof$Actual,
        predicted,
        event_level = "second"
      ),
      F1 = f_meas_vec(
        glm_oof$Actual,
        predicted,
        event_level = "second"
      )
    )
  }
)

best_threshold <- threshold_results %>%
  slice_max(F1, n = 1, with_ties = FALSE) %>%
  pull(Threshold)

best_threshold

threshold_results %>%
  pivot_longer(
    cols = -Threshold,
    names_to = "Metric",
    values_to = "Score"
  ) %>%
  ggplot(aes(
    x = Threshold,
    y = Score,
    colour = Metric
  )) +
  geom_line(linewidth = 1) +
  geom_vline(
    xintercept = best_threshold,
    linetype = "dashed"
  ) +
  labs(
    title = "Classification Threshold Selection",
    x = "Threshold",
    y = "Performance"
  ) +
  theme_minimal()

# 3.10 Test set predictions

glm_prob <- predict(
  glm_final,
  newdata = test,
  type = "response"
)

glm_pred_default <- factor(
  ifelse(glm_prob >= 0.5, "Yes", "No"),
  levels = c("No", "Yes")
)

glm_pred_optimised <- factor(
  ifelse(glm_prob >= best_threshold, "Yes", "No"),
  levels = c("No", "Yes")
)

# Confusion matrices

table(
  Predicted = glm_pred_default,
  Actual = test$churn
)

table(
  Predicted = glm_pred_optimised,
  Actual = test$churn
)

# Test set performance

glm_test_results <- bind_rows(
  evaluate_model(
    test$churn, glm_prob, threshold = 0.5
  ) %>%
    mutate(Threshold = 0.5),
  
  evaluate_model(
    test$churn, glm_prob, threshold = best_threshold
  ) %>%
    mutate(Threshold = best_threshold)
) %>%
  mutate(Model = "Logistic Regression") %>%
  select(Model, Threshold, everything())

glm_test_results

# 3.11 ROC curve

glm_roc <- pROC::roc(
  response = test$churn,
  predictor = glm_prob,
  levels = c("No", "Yes"),
  direction = "<",
  quiet = TRUE
)

pROC::auc(glm_roc)

pROC::ggroc(glm_roc, legacy.axes = TRUE) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed",
    colour = "grey"
  ) +
  labs(
    title = "ROC Curve: Logistic Regression",
    subtitle = paste(
      "AUC =", round(pROC::auc(glm_roc), 4)
    ),
    x = "False Positive Rate",
    y = "True Positive Rate"
  ) +
  theme_minimal()

# 3.12 Precision-recall curve

glm_test_predictions <- tibble(
  Actual = test$churn,
  Probability = glm_prob,
  Predicted_Default = glm_pred_default,
  Predicted_Optimised = glm_pred_optimised
)

glm_pr <- pr_curve(
  glm_test_predictions,
  Actual,
  Probability,
  event_level = "second"
)

ggplot(glm_pr, aes(x = recall, y = precision)) +
  geom_line(colour = "steelblue", linewidth = 1) +
  geom_hline(
    yintercept = mean(test$churn == "Yes"),
    linetype = "dashed",
    colour = "red"
  ) +
  labs(
    title = "Precision-Recall Curve: Logistic Regression",
    x = "Recall",
    y = "Precision"
  ) +
  theme_minimal()

# 3.13 Calibration analysis

glm_calibration <- glm_test_predictions %>%
  mutate(Bin = ntile(Probability, 10)) %>%
  group_by(Bin) %>%
  summarise(
    Predicted_Probability = mean(Probability),
    Observed_Probability = mean(Actual == "Yes"),
    n = n(),
    .groups = "drop"
  )

ggplot(
  glm_calibration,
  aes(x = Predicted_Probability,
      y = Observed_Probability)
) +
  geom_point(aes(size = n), colour = "steelblue") +
  geom_line(colour = "steelblue") +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed",
    colour = "red"
  ) +
  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  labs(
    title = "Calibration Plot: Logistic Regression",
    x = "Mean Predicted Probability",
    y = "Observed Churn Proportion"
  ) +
  theme_minimal()

# Brier score

mean((as.numeric(test$churn == "Yes") - glm_prob)^2)

# 3.14 Model diagnostics

glm_diagnostics <- augment(glm_final)

# Deviance residuals against fitted probabilities

ggplot(
  glm_diagnostics,
  aes(x = plogis(.fitted), y = .resid)
) +
  geom_point(alpha = 0.4) +
  geom_hline(
    yintercept = 0,
    linetype = "dashed",
    colour = "red"
  ) +
  labs(
    title = "Deviance Residuals vs Fitted Probabilities",
    x = "Fitted Probability",
    y = "Deviance Residual"
  ) +
  theme_minimal()

# Cook's distance

plot(
  cooks.distance(glm_final),
  type = "h",
  main = "Cook's Distance",
  xlab = "Observation",
  ylab = "Cook's Distance"
)

abline(
  h = 4 / nobs(glm_final),
  col = "red",
  lty = 2
)

# Potentially influential observations

which(
  cooks.distance(glm_final) > 4 / nobs(glm_final)
)

# Check convergence

glm_final$converged

# Final VIF

vif(glm_final)

# 3.15 Save models and results

dir.create("models", showWarnings = FALSE)
dir.create("results", showWarnings = FALSE)

saveRDS(glm_final, "models/glm_final.rds")

saveRDS(best_threshold, "models/glm_threshold.rds")

saveRDS(fold_groups, "data/processed/cv_folds.rds")

saveRDS(glm_test_predictions, "results/glm_predictions.rds")

saveRDS(cv_predictions, "results/glm_cv_predictions.rds")

write.csv(
  cv_results,
  "results/glm_cv_results.csv",
  row.names = FALSE
)

write.csv(
  cv_summary,
  "results/glm_cv_summary.csv",
  row.names = FALSE
)

write.csv(
  glm_test_results,
  "results/glm_test_results.csv",
  row.names = FALSE
)

write.csv(
  final_odds_ratios,
  "results/glm_odds_ratios.csv",
  row.names = FALSE
)

write.csv(
  threshold_results,
  "results/glm_threshold_results.csv",
  row.names = FALSE
)

