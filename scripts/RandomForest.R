# ============================================================
# PHASE 6: RANDOM FOREST
# ============================================================

library(tidyverse)
library(randomForest)
library(pROC)
library(PRROC)

set.seed(6100)

dir.create("models", showWarnings = FALSE)
dir.create("results", showWarnings = FALSE)
dir.create("plots", showWarnings = FALSE)


# ============================================================
# 6.1 Load Prepared Data
# ============================================================

# Reconstruct predictor profiles using the same method as Phase 3
train$profile <- do.call(paste, c(train[predictors], sep = "|"))

# Match observations to existing grouped CV folds
fold_id <- fold_groups$fold[
  match(train$profile, fold_groups$profile)
]

# Validate fold assignments
stopifnot(length(fold_id) == nrow(train))
stopifnot(!anyNA(fold_id))
stopifnot(length(unique(fold_id)) == 5)

# Check fold distribution and class balance
table(fold_id)
table(fold_id, train$churn)


# ============================================================
# 6.2 Evaluation Functions
# ============================================================

calculate_auc <- function(actual, probability) {
  
  roc_object <- pROC::roc(
    response = actual,
    predictor = probability,
    levels = c("No", "Yes"),
    direction = "<",
    quiet = TRUE
  )
  
  as.numeric(pROC::auc(roc_object))
}

calculate_pr_auc <- function(actual, probability) {
  
  PRROC::pr.curve(
    scores.class0 = probability[actual == "Yes"],
    scores.class1 = probability[actual == "No"],
    curve = FALSE
  )$auc.integral
}

safe_divide <- function(numerator, denominator) {
  ifelse(denominator == 0, 0, numerator / denominator)
}

evaluate_model <- function(actual, probability,
                           threshold = 0.5) {
  
  predicted <- factor(
    ifelse(probability >= threshold, "Yes", "No"),
    levels = c("No", "Yes")
  )
  
  tp <- sum(actual == "Yes" & predicted == "Yes")
  tn <- sum(actual == "No" & predicted == "No")
  fp <- sum(actual == "No" & predicted == "Yes")
  fn <- sum(actual == "Yes" & predicted == "No")
  
  accuracy <- safe_divide(tp + tn, tp + tn + fp + fn)
  sensitivity <- safe_divide(tp, tp + fn)
  specificity <- safe_divide(tn, tn + fp)
  precision <- safe_divide(tp, tp + fp)
  
  f1 <- safe_divide(
    2 * precision * sensitivity,
    precision + sensitivity
  )
  
  tibble(
    Threshold = threshold,
    Accuracy = accuracy,
    Sensitivity = sensitivity,
    Specificity = specificity,
    Precision = precision,
    F1 = f1,
    ROC_AUC = calculate_auc(actual, probability),
    PR_AUC = calculate_pr_auc(actual, probability),
    Brier = mean((as.numeric(actual == "Yes") - probability)^2),
    Error_Rate = 1 - accuracy
  )
}


# ============================================================
# 6.3 Initial Random Forest Model
# ============================================================

set.seed(6100)

rf_initial <- randomForest(
  formula = rf_formula,
  data = train,
  ntree = 500,
  mtry = floor(sqrt(length(predictors))),
  nodesize = 1,
  importance = TRUE
)

print(rf_initial)

rf_initial$confusion

plot(
  rf_initial,
  main = "Random Forest: Out-of-Bag Error"
)

legend(
  "topright",
  legend = colnames(rf_initial$err.rate),
  col = 1:ncol(rf_initial$err.rate),
  lty = 1,
  cex = 0.8
)

importance(rf_initial)

varImpPlot(
  rf_initial,
  main = "Initial Random Forest Variable Importance"
)


# ============================================================
# 6.4 Hyperparameter Tuning Grid
# ============================================================

# Selected tuning grid:
# mtry: number of predictors considered at each split
# nodesize: minimum terminal node size
# ntree: fixed at 500 trees

rf_grid <- expand.grid(
  mtry = c(2, 3, 4, 6, 8, 12),
  nodesize = c(1, 5, 10),
  ntree = 500
) %>%
  mutate(Model_ID = row_number()) %>%
  select(Model_ID, everything())

print(rf_grid)


# ============================================================
# 6.5 Grouped Five-Fold Cross-Validation
# ============================================================

rf_cv_results_list <- list()
rf_cv_predictions_list <- list()

counter <- 1

for (i in seq_len(nrow(rf_grid))) {
  
  for (k in sort(unique(fold_id))) {
    
    set.seed(6100 + k)
    
    fold_train <- train[fold_id != k, ]
    fold_valid <- train[fold_id == k, ]
    
    rf_cv_model <- randomForest(
      formula = rf_formula,
      data = fold_train,
      ntree = rf_grid$ntree[i],
      mtry = rf_grid$mtry[i],
      nodesize = rf_grid$nodesize[i],
      importance = FALSE
    )
    
    rf_cv_probability <- predict(
      rf_cv_model,
      newdata = fold_valid,
      type = "prob"
    )[, "Yes"]
    
    rf_cv_metrics <- evaluate_model(
      actual = fold_valid$churn,
      probability = rf_cv_probability,
      threshold = 0.5
    )
    
    rf_cv_results_list[[counter]] <- bind_cols(
      tibble(
        Model_ID = rf_grid$Model_ID[i],
        Fold = k,
        mtry = rf_grid$mtry[i],
        nodesize = rf_grid$nodesize[i],
        ntree = rf_grid$ntree[i]
      ),
      rf_cv_metrics
    )
    
    rf_cv_predictions_list[[counter]] <- tibble(
      Model_ID = rf_grid$Model_ID[i],
      Fold = k,
      Row_ID = which(fold_id == k),
      Actual = fold_valid$churn,
      Probability = rf_cv_probability
    )
    
    cat(
      "Model:", i, "/", nrow(rf_grid),
      "| Fold:", k,
      "| ROC-AUC:", round(rf_cv_metrics$ROC_AUC, 4),
      "\n"
    )
    
    counter <- counter + 1
  }
}

rf_cv_results <- bind_rows(rf_cv_results_list)
rf_cv_predictions <- bind_rows(rf_cv_predictions_list)

print(rf_cv_results)


# ============================================================
# 6.6 Cross-Validation Summary
# ============================================================

rf_cv_summary <- rf_cv_results %>%
  group_by(Model_ID, mtry, nodesize, ntree) %>%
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
    Mean_Brier = mean(Brier),
    Mean_Error_Rate = mean(Error_Rate),
    .groups = "drop"
  ) %>%
  arrange(desc(Mean_ROC_AUC), desc(Mean_PR_AUC))

print(rf_cv_summary, n = Inf, width = Inf)

rf_best_parameters <- rf_cv_summary %>%
  slice_head(n = 1)

print(rf_best_parameters, width = Inf)


# ============================================================
# 6.7 Hyperparameter Tuning Visualisation
# ============================================================

rf_tuning_plot <- ggplot(
  rf_cv_summary,
  aes(
    x = mtry,
    y = Mean_ROC_AUC,
    colour = factor(nodesize),
    group = factor(nodesize)
  )
) +
  geom_line(linewidth = 0.8) +
  geom_point(size = 2.5) +
  geom_errorbar(
    aes(
      ymin = Mean_ROC_AUC - SD_ROC_AUC,
      ymax = Mean_ROC_AUC + SD_ROC_AUC
    ),
    width = 0.15,
    alpha = 0.6
  ) +
  scale_x_continuous(breaks = unique(rf_grid$mtry)) +
  labs(
    title = "Random Forest Hyperparameter Tuning",
    subtitle = "Grouped five-fold cross-validation",
    x = "Number of Predictors per Split (mtry)",
    y = "Mean ROC-AUC",
    colour = "Node Size"
  ) +
  theme_minimal()

print(rf_tuning_plot)

ggsave(
  "plots/rf_hyperparameter_tuning.png",
  rf_tuning_plot,
  width = 8,
  height = 5,
  dpi = 300
)


# ============================================================
# 6.8 Threshold Optimisation
# ============================================================

rf_best_cv_predictions <- rf_cv_predictions %>%
  filter(Model_ID == rf_best_parameters$Model_ID) %>%
  arrange(Row_ID)

stopifnot(
  identical(
    rf_best_cv_predictions$Row_ID,
    seq_len(nrow(train))
  )
)

rf_threshold_grid <- seq(0.01, 0.99, by = 0.01)

rf_threshold_results <- map_dfr(
  rf_threshold_grid,
  function(t) {
    evaluate_model(
      actual = rf_best_cv_predictions$Actual,
      probability = rf_best_cv_predictions$Probability,
      threshold = t
    )
  }
)

rf_best_threshold <- rf_threshold_results %>%
  arrange(desc(F1), desc(Sensitivity)) %>%
  slice_head(n = 1) %>%
  pull(Threshold)

print(rf_best_threshold)

rf_threshold_results %>%
  filter(Threshold %in% c(0.5, rf_best_threshold)) %>%
  print(width = Inf)


# ============================================================
# 6.9 Threshold Optimisation Plot
# ============================================================

rf_threshold_plot <- rf_threshold_results %>%
  select(
    Threshold,
    Sensitivity,
    Specificity,
    Precision,
    F1
  ) %>%
  pivot_longer(
    cols = -Threshold,
    names_to = "Metric",
    values_to = "Value"
  ) %>%
  ggplot(
    aes(
      x = Threshold,
      y = Value,
      colour = Metric
    )
  ) +
  geom_line(linewidth = 0.8) +
  geom_vline(
    xintercept = rf_best_threshold,
    linetype = "dashed",
    colour = "black"
  ) +
  annotate(
    "text",
    x = rf_best_threshold,
    y = 0.1,
    label = paste("Optimal =", rf_best_threshold),
    hjust = -0.1
  ) +
  labs(
    title = "Random Forest Threshold Optimisation",
    subtitle = "Based on out-of-fold training predictions",
    x = "Classification Threshold",
    y = "Metric Value"
  ) +
  theme_minimal()

print(rf_threshold_plot)

ggsave(
  "plots/rf_threshold_optimisation.png",
  rf_threshold_plot,
  width = 8,
  height = 5,
  dpi = 300
)


# ============================================================
# 6.10 Fit Final Random Forest Model
# ============================================================

set.seed(6100)

rf_final <- randomForest(
  formula = rf_formula,
  data = train,
  ntree = rf_best_parameters$ntree,
  mtry = rf_best_parameters$mtry,
  nodesize = rf_best_parameters$nodesize,
  importance = TRUE
)

print(rf_final)

rf_final$confusion

rf_final$err.rate[nrow(rf_final$err.rate), ]


# ============================================================
# 6.11 Test Set Predictions
# ============================================================

rf_probability <- predict(
  rf_final,
  newdata = test,
  type = "prob"
)[, "Yes"]

rf_predictions <- tibble(
  Actual = test$churn,
  Probability = rf_probability,
  Predicted_Default = factor(
    ifelse(rf_probability >= 0.5, "Yes", "No"),
    levels = c("No", "Yes")
  ),
  Predicted_Optimised = factor(
    ifelse(
      rf_probability >= rf_best_threshold,
      "Yes",
      "No"
    ),
    levels = c("No", "Yes")
  )
)

head(rf_predictions)


# ============================================================
# 6.12 Confusion Matrices
# ============================================================

rf_confusion_default <- table(
  Actual = rf_predictions$Actual,
  Predicted = rf_predictions$Predicted_Default
)

rf_confusion_optimised <- table(
  Actual = rf_predictions$Actual,
  Predicted = rf_predictions$Predicted_Optimised
)

print(rf_confusion_default)

print(rf_confusion_optimised)


# ============================================================
# 6.13 Test Set Performance
# ============================================================

rf_test_results <- bind_rows(
  
  evaluate_model(
    actual = test$churn,
    probability = rf_probability,
    threshold = 0.5
  ) %>%
    mutate(
      Model = "Random Forest",
      Threshold_Type = "Default"
    ),
  
  evaluate_model(
    actual = test$churn,
    probability = rf_probability,
    threshold = rf_best_threshold
  ) %>%
    mutate(
      Model = "Random Forest",
      Threshold_Type = "Optimised"
    )
  
) %>%
  select(
    Model,
    Threshold_Type,
    everything()
  )

print(rf_test_results, width = Inf)


# ============================================================
# 6.14 ROC Curve
# ============================================================

rf_roc <- pROC::roc(
  response = test$churn,
  predictor = rf_probability,
  levels = c("No", "Yes"),
  direction = "<",
  quiet = TRUE
)

rf_roc_data <- tibble(
  FPR = 1 - rf_roc$specificities,
  TPR = rf_roc$sensitivities
) %>%
  arrange(FPR, TPR)

rf_roc_plot <- ggplot(
  rf_roc_data,
  aes(x = FPR, y = TPR)
) +
  geom_path(
    colour = "steelblue",
    linewidth = 1
  ) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed",
    colour = "grey50"
  ) +
  annotate(
    "text",
    x = 0.65,
    y = 0.2,
    label = paste(
      "AUC =",
      round(as.numeric(pROC::auc(rf_roc)), 4)
    )
  ) +
  coord_equal() +
  labs(
    title = "Random Forest ROC Curve",
    x = "False Positive Rate",
    y = "True Positive Rate"
  ) +
  theme_minimal()

print(rf_roc_plot)

ggsave(
  "plots/rf_roc_curve.png",
  rf_roc_plot,
  width = 6,
  height = 6,
  dpi = 300
)


# ============================================================
# 6.15 Precision-Recall Curve
# ============================================================

rf_pr <- PRROC::pr.curve(
  scores.class0 = rf_probability[test$churn == "Yes"],
  scores.class1 = rf_probability[test$churn == "No"],
  curve = TRUE
)

rf_pr_data <- tibble(
  Recall = rf_pr$curve[, 1],
  Precision = rf_pr$curve[, 2]
)

rf_pr_plot <- ggplot(
  rf_pr_data,
  aes(x = Recall, y = Precision)
) +
  geom_path(
    colour = "steelblue",
    linewidth = 1
  ) +
  geom_hline(
    yintercept = mean(test$churn == "Yes"),
    linetype = "dashed",
    colour = "grey50"
  ) +
  annotate(
    "text",
    x = 0.35,
    y = 0.2,
    label = paste(
      "PR-AUC =",
      round(rf_pr$auc.integral, 4)
    )
  ) +
  coord_cartesian(
    xlim = c(0, 1),
    ylim = c(0, 1)
  ) +
  labs(
    title = "Random Forest Precision-Recall Curve",
    x = "Recall",
    y = "Precision"
  ) +
  theme_minimal()

print(rf_pr_plot)

ggsave(
  "plots/rf_precision_recall_curve.png",
  rf_pr_plot,
  width = 6,
  height = 6,
  dpi = 300
)


# ============================================================
# 6.16 Variable Importance
# ============================================================

rf_importance <- as.data.frame(
  importance(rf_final)
) %>%
  rownames_to_column("Variable") %>%
  arrange(desc(MeanDecreaseAccuracy))

print(rf_importance)

rf_importance_accuracy_plot <- ggplot(
  rf_importance,
  aes(
    x = reorder(Variable, MeanDecreaseAccuracy),
    y = MeanDecreaseAccuracy
  )
) +
  geom_col(fill = "steelblue") +
  coord_flip() +
  labs(
    title = "Random Forest Variable Importance",
    subtitle = "Permutation-based importance",
    x = "Predictor",
    y = "Mean Decrease in Accuracy"
  ) +
  theme_minimal()

print(rf_importance_accuracy_plot)

ggsave(
  "plots/rf_variable_importance_accuracy.png",
  rf_importance_accuracy_plot,
  width = 8,
  height = 5,
  dpi = 300
)

rf_importance_gini_plot <- ggplot(
  rf_importance,
  aes(
    x = reorder(Variable, MeanDecreaseGini),
    y = MeanDecreaseGini
  )
) +
  geom_col(fill = "darkorange") +
  coord_flip() +
  labs(
    title = "Random Forest Variable Importance",
    x = "Predictor",
    y = "Mean Decrease in Gini Impurity"
  ) +
  theme_minimal()

print(rf_importance_gini_plot)

ggsave(
  "plots/rf_variable_importance_gini.png",
  rf_importance_gini_plot,
  width = 8,
  height = 5,
  dpi = 300
)


# ============================================================
# 6.17 Out-of-Bag Error Convergence
# ============================================================

rf_oob_data <- as.data.frame(rf_final$err.rate) %>%
  mutate(Trees = row_number()) %>%
  pivot_longer(
    cols = -Trees,
    names_to = "Class",
    values_to = "Error"
  )

rf_oob_plot <- ggplot(
  rf_oob_data,
  aes(
    x = Trees,
    y = Error,
    colour = Class
  )
) +
  geom_line(linewidth = 0.7) +
  labs(
    title = "Random Forest Out-of-Bag Error",
    x = "Number of Trees",
    y = "Out-of-Bag Error Rate",
    colour = "Class"
  ) +
  theme_minimal()

print(rf_oob_plot)

ggsave(
  "plots/rf_oob_error.png",
  rf_oob_plot,
  width = 8,
  height = 5,
  dpi = 300
)


# ============================================================
# 6.18 Calibration Plot
# ============================================================

rf_calibration <- rf_predictions %>%
  mutate(
    Actual_Numeric = as.numeric(Actual == "Yes"),
    Bin = cut(
      Probability,
      breaks = seq(0, 1, by = 0.1),
      include.lowest = TRUE
    )
  ) %>%
  group_by(Bin) %>%
  summarise(
    Mean_Predicted = mean(Probability),
    Observed_Proportion = mean(Actual_Numeric),
    Count = n(),
    .groups = "drop"
  )

print(rf_calibration)

rf_calibration_plot <- ggplot(
  rf_calibration,
  aes(
    x = Mean_Predicted,
    y = Observed_Proportion
  )
) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed",
    colour = "grey50"
  ) +
  geom_line(
    colour = "steelblue",
    linewidth = 0.8
  ) +
  geom_point(
    aes(size = Count),
    colour = "steelblue"
  ) +
  coord_equal(
    xlim = c(0, 1),
    ylim = c(0, 1)
  ) +
  labs(
    title = "Random Forest Calibration Plot",
    x = "Mean Predicted Probability",
    y = "Observed Churn Proportion",
    size = "Observations"
  ) +
  theme_minimal()

print(rf_calibration_plot)

ggsave(
  "plots/rf_calibration.png",
  rf_calibration_plot,
  width = 6,
  height = 6,
  dpi = 300
)


# ============================================================
# 6.19 Training and Test Performance Comparison
# ============================================================

rf_train_probability <- predict(
  rf_final,
  newdata = train,
  type = "prob"
)[, "Yes"]

rf_performance_comparison <- bind_rows(
  
  evaluate_model(
    train$churn,
    rf_train_probability,
    rf_best_threshold
  ) %>%
    mutate(Dataset = "Training"),
  
  evaluate_model(
    rf_best_cv_predictions$Actual,
    rf_best_cv_predictions$Probability,
    rf_best_threshold
  ) %>%
    mutate(Dataset = "Cross-Validation"),
  
  evaluate_model(
    test$churn,
    rf_probability,
    rf_best_threshold
  ) %>%
    mutate(Dataset = "Test")
  
) %>%
  select(Dataset, everything())

print(rf_performance_comparison, width = Inf)


# ============================================================
# 6.20 Save Model and Results
# ============================================================

saveRDS(
  rf_final,
  "models/rf_final.rds"
)

saveRDS(
  rf_best_parameters,
  "models/rf_best_parameters.rds"
)

saveRDS(
  rf_best_threshold,
  "models/rf_best_threshold.rds"
)

saveRDS(
  rf_predictions,
  "results/rf_predictions.rds"
)

saveRDS(
  rf_best_cv_predictions,
  "results/rf_cv_predictions.rds"
)

write_csv(
  rf_predictions,
  "results/rf_predictions.csv"
)

write_csv(
  rf_cv_results,
  "results/rf_cv_results.csv"
)

write_csv(
  rf_cv_summary,
  "results/rf_cv_summary.csv"
)

write_csv(
  rf_threshold_results,
  "results/rf_threshold_results.csv"
)

write_csv(
  rf_test_results,
  "results/rf_test_results.csv"
)

write_csv(
  rf_importance,
  "results/rf_variable_importance.csv"
)

write_csv(
  rf_calibration,
  "results/rf_calibration.csv"
)

write_csv(
  rf_performance_comparison,
  "results/rf_performance_comparison.csv"
)

write.csv(
  rf_confusion_default,
  "results/rf_confusion_default.csv"
)

write.csv(
  rf_confusion_optimised,
  "results/rf_confusion_optimised.csv"
)


# ============================================================
# 6.21 Final Summary
# ============================================================

cat("\nBest Random Forest Hyperparameters:\n")
print(rf_best_parameters, width = Inf)

cat("\nOptimal Classification Threshold:\n")
print(rf_best_threshold)

cat("\nTest Set Performance:\n")
print(rf_test_results, width = Inf)

cat("\nTraining, CV and Test Comparison:\n")
print(rf_performance_comparison, width = Inf)

cat("\nVariable Importance:\n")
print(rf_importance)
