# Phase 4: Support Vector Machine (SVM)
# Assumed Phase 4 covers SVM.
# File: 04_svm.R

library(e1071)
library(pROC)
library(PRROC)
library(dplyr)
library(ggplot2)

set.seed(123)

# 4.1 Load data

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

svm_formula <- reformulate(predictors, response = "churn")

dir.create("models", showWarnings = FALSE)
dir.create("results", showWarnings = FALSE)

# 4.2 Initial SVM models

svm_linear <- svm(
  svm_formula,
  data = train,
  kernel = "linear",
  cost = 1,
  scale = TRUE,
  probability = TRUE
)

svm_radial <- svm(
  svm_formula,
  data = train,
  kernel = "radial",
  cost = 1,
  gamma = 1 / length(predictors),
  scale = TRUE,
  probability = TRUE
)

summary(svm_linear)
summary(svm_radial)

# 4.3 Load grouped cross-validation folds

fold_groups <- readRDS("data/processed/cv_folds.rds")

train$profile <- do.call(
  paste, c(train[predictors], sep = "|")
)

fold_id <- fold_groups$fold[
  match(train$profile, fold_groups$profile)
]

stopifnot(
  length(fold_id) == nrow(train),
  !anyNA(fold_id),
  all(fold_id %in% 1:5)
)

# Check fold distribution

table(fold_id)

# Check churn distribution across folds

table(fold_id, train$churn)

# 4.4 Hyperparameter grid

linear_grid <- data.frame(
  kernel = "linear",
  cost = c(0.01, 0.1, 1, 10, 100),
  gamma = NA_real_
)

radial_grid <- expand.grid(
  kernel = "radial",
  cost = c(0.01, 0.1, 1, 10, 100),
  gamma = c(0.001, 0.01, 0.1, 0.5, 1),
  stringsAsFactors = FALSE
)

svm_grid <- bind_rows(linear_grid, radial_grid)

# 4.5 Evaluation function

evaluate_model <- function(actual, probability, threshold = 0.5) {
  
  predicted <- factor(
    ifelse(probability >= threshold, "Yes", "No"),
    levels = c("No", "Yes")
  )
  
  cm <- table(Actual = actual, Predicted = predicted)
  
  TN <- cm["No", "No"]
  FP <- cm["No", "Yes"]
  FN <- cm["Yes", "No"]
  TP <- cm["Yes", "Yes"]
  
  sensitivity <- TP / (TP + FN)
  specificity <- TN / (TN + FP)
  
  precision <- ifelse(
    TP + FP == 0, 0, TP / (TP + FP)
  )
  
  f1 <- ifelse(
    precision + sensitivity == 0,
    0,
    2 * precision * sensitivity /
      (precision + sensitivity)
  )
  
  roc_auc <- as.numeric(
    auc(
      roc(
        actual,
        probability,
        levels = c("No", "Yes"),
        direction = "<",
        quiet = TRUE
      )
    )
  )
  
  pr_auc <- pr.curve(
    scores.class0 = probability[actual == "Yes"],
    scores.class1 = probability[actual == "No"]
  )$auc.integral
  
  data.frame(
    Threshold = threshold,
    Accuracy = (TP + TN) / sum(cm),
    Sensitivity = sensitivity,
    Specificity = specificity,
    Precision = precision,
    F1 = f1,
    ROC_AUC = roc_auc,
    PR_AUC = pr_auc,
    Error_Rate = (FP + FN) / sum(cm)
  )
}

# 4.6 SVM fitting function

fit_svm <- function(data, kernel, cost, gamma) {
  
  arguments <- list(
    formula = svm_formula,
    data = data,
    kernel = kernel,
    cost = cost,
    scale = TRUE,
    probability = TRUE
  )
  
  if (kernel == "radial") {
    arguments$gamma <- gamma
  }
  
  do.call(e1071::svm, arguments)
}

# 4.7 Grouped 5-fold cross-validation

svm_cv_results <- list()
svm_cv_predictions <- list()

counter <- 1

for (i in seq_len(nrow(svm_grid))) {
  
  for (k in 1:5) {
    
    cv_train <- train[fold_id != k, ]
    cv_valid <- train[fold_id == k, ]
    
    model <- fit_svm(
      data = cv_train,
      kernel = svm_grid$kernel[i],
      cost = svm_grid$cost[i],
      gamma = svm_grid$gamma[i]
    )
    
    prediction <- predict(
      model,
      newdata = cv_valid,
      probability = TRUE
    )
    
    probability <- attr(prediction, "probabilities")[, "Yes"]
    
    svm_cv_results[[counter]] <- cbind(
      Model_ID = i,
      Fold = k,
      svm_grid[i, ],
      evaluate_model(cv_valid$churn, probability)
    )
    
    svm_cv_predictions[[counter]] <- data.frame(
      Model_ID = i,
      Fold = k,
      Row_ID = which(fold_id == k),
      Actual = cv_valid$churn,
      Probability = probability
    )
    
    counter <- counter + 1
  }
}

svm_cv_results <- bind_rows(svm_cv_results)
svm_cv_predictions <- bind_rows(svm_cv_predictions)

# 4.8 Compare cross-validation performance

svm_cv_summary <- svm_cv_results %>%
  group_by(Model_ID, kernel, cost, gamma) %>%
  summarise(
    Mean_ROC_AUC = mean(ROC_AUC),
    SD_ROC_AUC = sd(ROC_AUC),
    Mean_PR_AUC = mean(PR_AUC),
    SD_PR_AUC = sd(PR_AUC),
    Mean_Accuracy = mean(Accuracy),
    Mean_Sensitivity = mean(Sensitivity),
    Mean_Specificity = mean(Specificity),
    Mean_Precision = mean(Precision),
    Mean_F1 = mean(F1),
    Mean_Error_Rate = mean(Error_Rate),
    .groups = "drop"
  ) %>%
  arrange(desc(Mean_ROC_AUC))

print(svm_cv_summary)

# 4.9 Select optimal hyperparameters

best_svm <- svm_cv_summary %>%
  slice_max(Mean_ROC_AUC, n = 1, with_ties = FALSE)

print(best_svm)

# 4.10 Linear kernel tuning plot

svm_cv_summary %>%
  filter(kernel == "linear") %>%
  ggplot(aes(x = cost, y = Mean_ROC_AUC)) +
  geom_line(colour = "steelblue", linewidth = 1) +
  geom_point(colour = "steelblue", size = 3) +
  geom_errorbar(
    aes(
      ymin = Mean_ROC_AUC - SD_ROC_AUC,
      ymax = Mean_ROC_AUC + SD_ROC_AUC
    ),
    width = 0.1
  ) +
  scale_x_log10() +
  labs(
    title = "Linear SVM Hyperparameter Tuning",
    x = "Cost",
    y = "Mean Cross-Validation ROC-AUC"
  ) +
  theme_minimal()

# 4.11 Radial kernel tuning plot

svm_cv_summary %>%
  filter(kernel == "radial") %>%
  ggplot(
    aes(
      x = cost,
      y = Mean_ROC_AUC,
      colour = factor(gamma),
      group = factor(gamma)
    )
  ) +
  geom_line(linewidth = 1) +
  geom_point(size = 2) +
  scale_x_log10() +
  labs(
    title = "Radial SVM Hyperparameter Tuning",
    x = "Cost",
    y = "Mean Cross-Validation ROC-AUC",
    colour = "Gamma"
  ) +
  theme_minimal()

# 4.12 Radial kernel heatmap

svm_cv_summary %>%
  filter(kernel == "radial") %>%
  ggplot(
    aes(
      x = factor(cost),
      y = factor(gamma),
      fill = Mean_ROC_AUC
    )
  ) +
  geom_tile(colour = "white") +
  geom_text(
    aes(label = round(Mean_ROC_AUC, 3))
  ) +
  scale_fill_gradient(
    low = "white",
    high = "steelblue"
  ) +
  labs(
    title = "Radial SVM Cross-Validation Performance",
    x = "Cost",
    y = "Gamma",
    fill = "ROC-AUC"
  ) +
  theme_minimal()

# 4.13 Threshold optimisation using out-of-fold predictions

svm_oof <- svm_cv_predictions %>%
  filter(Model_ID == best_svm$Model_ID) %>%
  arrange(Row_ID)

thresholds <- seq(0.01, 0.99, by = 0.01)

svm_threshold_results <- bind_rows(
  lapply(thresholds, function(t) {
    evaluate_model(
      actual = svm_oof$Actual,
      probability = svm_oof$Probability,
      threshold = t
    )
  })
)

svm_threshold <- svm_threshold_results %>%
  slice_max(F1, n = 1, with_ties = FALSE) %>%
  pull(Threshold)

print(svm_threshold)

# 4.14 Threshold optimisation plot

ggplot(svm_threshold_results, aes(x = Threshold)) +
  geom_line(aes(y = F1, colour = "F1"), linewidth = 1) +
  geom_line(
    aes(y = Sensitivity, colour = "Sensitivity"),
    linewidth = 1
  ) +
  geom_line(
    aes(y = Specificity, colour = "Specificity"),
    linewidth = 1
  ) +
  geom_line(
    aes(y = Precision, colour = "Precision"),
    linewidth = 1
  ) +
  geom_vline(
    xintercept = svm_threshold,
    linetype = "dashed"
  ) +
  labs(
    title = "SVM Classification Threshold Optimisation",
    y = "Performance",
    colour = "Metric"
  ) +
  theme_minimal()

# 4.15 Fit final SVM model

set.seed(123)

svm_final <- fit_svm(
  data = train,
  kernel = best_svm$kernel,
  cost = best_svm$cost,
  gamma = best_svm$gamma
)

summary(svm_final)

svm_final$tot.nSV
svm_final$nSV

# 4.16 Test set predictions

svm_prediction <- predict(
  svm_final,
  newdata = test,
  probability = TRUE
)

svm_probability <- attr(
  svm_prediction, "probabilities"
)[, "Yes"]

svm_class_default <- factor(
  ifelse(svm_probability >= 0.5, "Yes", "No"),
  levels = c("No", "Yes")
)

svm_class_optimised <- factor(
  ifelse(svm_probability >= svm_threshold, "Yes", "No"),
  levels = c("No", "Yes")
)

# 4.17 Confusion matrices

svm_cm_default <- table(
  Actual = test$churn,
  Predicted = svm_class_default
)

svm_cm_optimised <- table(
  Actual = test$churn,
  Predicted = svm_class_optimised
)

print(svm_cm_default)
print(svm_cm_optimised)

# 4.18 Test set performance

svm_test_results <- bind_rows(
  cbind(
    Model = "SVM",
    Threshold_Type = "Default",
    evaluate_model(
      test$churn,
      svm_probability,
      threshold = 0.5
    )
  ),
  cbind(
    Model = "SVM",
    Threshold_Type = "Optimised",
    evaluate_model(
      test$churn,
      svm_probability,
      threshold = svm_threshold
    )
  )
)

print(svm_test_results)

# 4.19 ROC curve

svm_roc <- roc(
  test$churn,
  svm_probability,
  levels = c("No", "Yes"),
  direction = "<",
  quiet = TRUE
)

plot(
  svm_roc,
  col = "steelblue",
  lwd = 2,
  legacy.axes = TRUE,
  print.auc = TRUE,
  main = "SVM ROC Curve"
)

abline(a = 0, b = 1, lty = 2, col = "grey")

# 4.20 Precision-recall curve

svm_pr <- pr.curve(
  scores.class0 = svm_probability[test$churn == "Yes"],
  scores.class1 = svm_probability[test$churn == "No"],
  curve = TRUE
)

plot(
  svm_pr,
  main = "SVM Precision-Recall Curve"
)

abline(
  h = mean(test$churn == "Yes"),
  lty = 2,
  col = "grey"
)

# 4.21 Predicted probability distribution

svm_predictions <- data.frame(
  Actual = test$churn,
  Probability = svm_probability,
  Predicted_Default = svm_class_default,
  Predicted_Optimised = svm_class_optimised
)

ggplot(
  svm_predictions,
  aes(x = Probability, fill = Actual)
) +
  geom_density(alpha = 0.4) +
  geom_vline(
    xintercept = svm_threshold,
    linetype = "dashed"
  ) +
  labs(
    title = "Distribution of SVM Predicted Probabilities",
    x = "Predicted Probability of Churn",
    y = "Density",
    fill = "Actual Churn"
  ) +
  theme_minimal()

# 4.22 Save models and predictions

saveRDS(svm_final, "models/svm_final.rds")

saveRDS(svm_threshold, "models/svm_threshold.rds")

saveRDS(svm_predictions, "results/svm_predictions.rds")

saveRDS(
  svm_cv_predictions,
  "results/svm_cv_predictions.rds"
)

# 4.23 Export results

write.csv(
  svm_cv_results,
  "results/svm_cv_results.csv",
  row.names = FALSE
)

write.csv(
  svm_cv_summary,
  "results/svm_cv_summary.csv",
  row.names = FALSE
)

write.csv(
  best_svm,
  "results/svm_best_parameters.csv",
  row.names = FALSE
)

write.csv(
  svm_test_results,
  "results/svm_test_results.csv",
  row.names = FALSE
)

write.csv(
  svm_threshold_results,
  "results/svm_threshold_results.csv",
  row.names = FALSE
)