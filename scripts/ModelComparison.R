# ============================================================
# Phase 7: Model Comparison and Evaluation
# ============================================================

library(tidyverse)
library(pROC)
library(PRROC)

set.seed(123)

dir.create("results", showWarnings = FALSE, recursive = TRUE)
dir.create("figures", showWarnings = FALSE, recursive = TRUE)

# ============================================================
# 7.1 Import Model Predictions
# ============================================================

test <- readRDS("data/processed/test.rds")

read_predictions <- function(model) {
  
  rds_path <- paste0("results/", model, "_predictions.rds")
  csv_path <- paste0("results/", model, "_predictions.csv")
  
  if (file.exists(rds_path)) {
    readRDS(rds_path)
  } else if (file.exists(csv_path)) {
    read.csv(csv_path)
  } else {
    stop(paste("Prediction file missing for", model))
  }
}

glm_predictions <- read_predictions("glm")
svm_predictions <- read_predictions("svm")
dnn_predictions <- read_predictions("dnn")
rf_predictions <- read_predictions("rf")

model_names <- c(
  "Logistic Regression",
  "Support Vector Machine",
  "Deep Neural Network",
  "Random Forest"
)

prediction_list <- setNames(
  list(
    glm_predictions,
    svm_predictions,
    dnn_predictions,
    rf_predictions
  ),
  model_names
)

actual <- factor(test$churn, levels = c("No", "Yes"))

# Check consistency across models

for (pred in prediction_list) {
  
  stopifnot(
    nrow(pred) == nrow(test),
    identical(as.character(pred$Actual), as.character(actual)),
    all(is.finite(pred$Probability)),
    all(pred$Probability >= 0 & pred$Probability <= 1),
    all(pred$Predicted_Default %in% c("No", "Yes")),
    all(pred$Predicted_Optimised %in% c("No", "Yes"))
  )
}

all_predictions <- bind_rows(
  prediction_list,
  .id = "Model"
) %>%
  mutate(
    Actual = factor(Actual, levels = c("No", "Yes")),
    Predicted_Default = factor(
      Predicted_Default, levels = c("No", "Yes")
    ),
    Predicted_Optimised = factor(
      Predicted_Optimised, levels = c("No", "Yes")
    )
  )

# ============================================================
# 7.2 Import Optimal Classification Thresholds
# ============================================================

thresholds <- c(
  "Logistic Regression" =
    readRDS("models/glm_threshold.rds"),
  "Support Vector Machine" =
    readRDS("models/svm_threshold.rds"),
  "Deep Neural Network" =
    readRDS("models/dnn_threshold.rds"),
  "Random Forest" =
    readRDS("models/rf_best_threshold.rds")
)

threshold_comparison <- data.frame(
  Model = names(thresholds),
  Default_Threshold = 0.5,
  Optimised_Threshold = as.numeric(thresholds)
)

threshold_comparison

write.csv(
  threshold_comparison,
  "results/model_threshold_comparison.csv",
  row.names = FALSE
)

# ============================================================
# 7.3 Evaluation Function
# ============================================================

safe_divide <- function(x, y) {
  if (y == 0) NA_real_ else x / y
}

evaluate_model <- function(actual, predicted, probability) {
  
  actual <- factor(actual, levels = c("No", "Yes"))
  predicted <- factor(predicted, levels = c("No", "Yes"))
  
  cm <- table(Actual = actual, Predicted = predicted)
  
  TN <- cm["No", "No"]
  FP <- cm["No", "Yes"]
  FN <- cm["Yes", "No"]
  TP <- cm["Yes", "Yes"]
  
  accuracy <- safe_divide(TP + TN, sum(cm))
  sensitivity <- safe_divide(TP, TP + FN)
  specificity <- safe_divide(TN, TN + FP)
  precision <- safe_divide(TP, TP + FP)
  
  f1 <- safe_divide(2 * TP, 2 * TP + FP + FN)
  
  balanced_accuracy <- (sensitivity + specificity) / 2
  
  roc_obj <- pROC::roc(
    response = actual,
    predictor = probability,
    levels = c("No", "Yes"),
    direction = "<",
    quiet = TRUE
  )
  
  pr_obj <- PRROC::pr.curve(
    scores.class0 = probability[actual == "Yes"],
    scores.class1 = probability[actual == "No"],
    curve = TRUE
  )
  
  y <- as.numeric(actual == "Yes")
  
  brier <- mean((probability - y)^2)
  
  p <- pmin(pmax(probability, 1e-15), 1 - 1e-15)
  
  log_loss <- -mean(y * log(p) + (1 - y) * log(1 - p))
  
  mcc <- safe_divide(
    TP * TN - FP * FN,
    sqrt(
      as.numeric(TP + FP) *
        (TP + FN) *
        (TN + FP) *
        (TN + FN)
    )
  )
  
  data.frame(
    Accuracy = accuracy,
    Error_Rate = 1 - accuracy,
    Sensitivity = sensitivity,
    Specificity = specificity,
    Precision = precision,
    F1 = f1,
    Balanced_Accuracy = balanced_accuracy,
    ROC_AUC = as.numeric(pROC::auc(roc_obj)),
    PR_AUC = pr_obj$auc.integral,
    Brier = brier,
    Log_Loss = log_loss,
    MCC = mcc,
    TP = TP,
    TN = TN,
    FP = FP,
    FN = FN
  )
}

# ============================================================
# 7.4 Compare Models at Default Threshold
# ============================================================

default_results <- all_predictions %>%
  group_by(Model) %>%
  group_modify(~ evaluate_model(
    actual = .x$Actual,
    predicted = .x$Predicted_Default,
    probability = .x$Probability
  )) %>%
  ungroup() %>%
  mutate(Threshold = 0.5, .after = Model) %>%
  arrange(desc(PR_AUC))

default_results

write.csv(
  default_results,
  "results/model_comparison_default.csv",
  row.names = FALSE
)

# ============================================================
# 7.5 Compare Models at Optimised Threshold
# ============================================================

optimised_results <- all_predictions %>%
  group_by(Model) %>%
  group_modify(~ evaluate_model(
    actual = .x$Actual,
    predicted = .x$Predicted_Optimised,
    probability = .x$Probability
  )) %>%
  ungroup() %>%
  left_join(
    threshold_comparison %>%
      select(Model, Threshold = Optimised_Threshold),
    by = "Model"
  ) %>%
  relocate(Threshold, .after = Model) %>%
  arrange(desc(PR_AUC))

optimised_results

write.csv(
  optimised_results,
  "results/model_comparison_optimised.csv",
  row.names = FALSE
)

# ============================================================
# 7.6 Majority Class Baseline
# ============================================================

train <- readRDS("data/processed/train.rds")

baseline_probability <- mean(train$churn == "Yes")

baseline_predicted <- factor(
  rep("No", nrow(test)),
  levels = c("No", "Yes")
)

baseline_results <- evaluate_model(
  actual = actual,
  predicted = baseline_predicted,
  probability = rep(baseline_probability, nrow(test))
) %>%
  mutate(
    Model = "Majority Class Baseline",
    Threshold = NA_real_,
    .before = Accuracy
  )

baseline_results

final_comparison <- bind_rows(
  optimised_results,
  baseline_results
) %>%
  arrange(desc(PR_AUC))

final_comparison

write.csv(
  final_comparison,
  "results/final_model_comparison.csv",
  row.names = FALSE
)

# ============================================================
# 7.7 Effect of Threshold Optimisation
# ============================================================

threshold_effect <- default_results %>%
  select(
    Model,
    Accuracy_Default = Accuracy,
    Sensitivity_Default = Sensitivity,
    Precision_Default = Precision,
    Specificity_Default = Specificity,
    F1_Default = F1
  ) %>%
  left_join(
    optimised_results %>%
      select(
        Model,
        Threshold,
        Accuracy_Optimised = Accuracy,
        Sensitivity_Optimised = Sensitivity,
        Precision_Optimised = Precision,
        Specificity_Optimised = Specificity,
        F1_Optimised = F1
      ),
    by = "Model"
  ) %>%
  mutate(
    Accuracy_Change = Accuracy_Optimised - Accuracy_Default,
    Sensitivity_Change = Sensitivity_Optimised -
      Sensitivity_Default,
    Precision_Change = Precision_Optimised - Precision_Default,
    Specificity_Change = Specificity_Optimised -
      Specificity_Default,
    F1_Change = F1_Optimised - F1_Default
  )

threshold_effect

write.csv(
  threshold_effect,
  "results/threshold_optimisation_comparison.csv",
  row.names = FALSE
)

# ============================================================
# 7.8 Combined ROC Curves
# ============================================================

roc_objects <- lapply(
  prediction_list,
  function(pred) {
    pROC::roc(
      response = actual,
      predictor = pred$Probability,
      levels = c("No", "Yes"),
      direction = "<",
      quiet = TRUE
    )
  }
)

roc_labels <- sapply(
  model_names,
  function(model) {
    paste0(
      model,
      " (AUC = ",
      round(as.numeric(pROC::auc(roc_objects[[model]])), 4),
      ")"
    )
  }
)

names(roc_objects) <- roc_labels

roc_plot <- pROC::ggroc(
  roc_objects,
  legacy.axes = TRUE,
  linewidth = 1.1
) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed",
    colour = "grey50"
  ) +
  coord_equal() +
  labs(
    title = "ROC Curve Comparison",
    x = "False Positive Rate",
    y = "True Positive Rate",
    colour = "Model"
  ) +
  theme_minimal() +
  theme(legend.position = "bottom")

print(roc_plot)

ggsave(
  "figures/model_roc_comparison.png",
  roc_plot,
  width = 9,
  height = 7,
  dpi = 300
)

# ============================================================
# 7.9 Combined Precision-Recall Curves
# ============================================================

pr_data <- bind_rows(
  lapply(model_names, function(model) {
    
    pred <- prediction_list[[model]]
    
    pr <- PRROC::pr.curve(
      scores.class0 = pred$Probability[actual == "Yes"],
      scores.class1 = pred$Probability[actual == "No"],
      curve = TRUE
    )
    
    data.frame(
      Model = paste0(
        model,
        " (AUC = ",
        round(pr$auc.integral, 4),
        ")"
      ),
      Recall = pr$curve[, 1],
      Precision = pr$curve[, 2]
    )
  })
)

pr_baseline <- mean(actual == "Yes")

pr_plot <- ggplot(
  pr_data,
  aes(x = Recall, y = Precision, colour = Model)
) +
  geom_line(linewidth = 1.1) +
  geom_hline(
    yintercept = pr_baseline,
    linetype = "dashed",
    colour = "grey50"
  ) +
  coord_cartesian(xlim = c(0, 1), ylim = c(0, 1)) +
  labs(
    title = "Precision-Recall Curve Comparison",
    x = "Recall",
    y = "Precision",
    colour = "Model"
  ) +
  theme_minimal() +
  theme(legend.position = "bottom")

print(pr_plot)

ggsave(
  "figures/model_pr_comparison.png",
  pr_plot,
  width = 9,
  height = 7,
  dpi = 300
)

# ============================================================
# 7.10 Classification Metrics Comparison
# ============================================================

metrics_long <- final_comparison %>%
  select(
    Model,
    Accuracy,
    Sensitivity,
    Specificity,
    Precision,
    F1,
    Balanced_Accuracy,
    ROC_AUC,
    PR_AUC
  ) %>%
  pivot_longer(
    cols = -Model,
    names_to = "Metric",
    values_to = "Value"
  )

metrics_plot <- ggplot(
  metrics_long,
  aes(x = Model, y = Value, fill = Model)
) +
  geom_col(width = 0.7, na.rm = TRUE) +
  geom_text(
    aes(label = sprintf("%.3f", Value)),
    vjust = -0.4,
    size = 3,
    na.rm = TRUE
  ) +
  facet_wrap(~ Metric, ncol = 4) +
  scale_y_continuous(limits = c(0, 1.1)) +
  labs(
    title = "Classification Performance Comparison",
    subtitle = "Optimised classification thresholds",
    x = NULL,
    y = "Metric Value"
  ) +
  theme_minimal() +
  theme(
    axis.text.x = element_blank(),
    axis.ticks.x = element_blank(),
    legend.position = "bottom"
  ) +
  guides(fill = guide_legend(nrow = 2))

print(metrics_plot)

ggsave(
  "figures/classification_metrics_comparison.png",
  metrics_plot,
  width = 14,
  height = 8,
  dpi = 300
)

# ============================================================
# 7.11 Confusion Matrix Comparison
# ============================================================

confusion_data <- all_predictions %>%
  group_by(Model, Actual, Predicted_Optimised, .drop = FALSE) %>%
  summarise(Count = n(), .groups = "drop") %>%
  group_by(Model, Actual) %>%
  mutate(Proportion = Count / sum(Count)) %>%
  ungroup()

confusion_plot <- ggplot(
  confusion_data,
  aes(
    x = Predicted_Optimised,
    y = Actual,
    fill = Proportion
  )
) +
  geom_tile(colour = "white") +
  geom_text(
    aes(label = paste0(
      Count,
      "\n(",
      round(Proportion * 100, 1),
      "%)"
    )),
    size = 4
  ) +
  scale_fill_gradient(
    low = "white",
    high = "steelblue",
    limits = c(0, 1)
  ) +
  facet_wrap(~ Model, ncol = 2) +
  labs(
    title = "Confusion Matrix Comparison",
    subtitle = "Optimised thresholds",
    x = "Predicted Class",
    y = "Actual Class",
    fill = "Proportion"
  ) +
  coord_equal() +
  theme_minimal()

print(confusion_plot)

ggsave(
  "figures/model_confusion_matrices.png",
  confusion_plot,
  width = 9,
  height = 8,
  dpi = 300
)

write.csv(
  confusion_data,
  "results/model_confusion_matrices.csv",
  row.names = FALSE
)

# ============================================================
# 7.12 Probability Calibration
# ============================================================

calibration_data <- all_predictions %>%
  mutate(
    Outcome = as.numeric(Actual == "Yes"),
    Bin = cut(
      Probability,
      breaks = seq(0, 1, by = 0.1),
      include.lowest = TRUE
    )
  ) %>%
  group_by(Model, Bin) %>%
  summarise(
    Mean_Predicted = mean(Probability),
    Observed_Churn = mean(Outcome),
    Observations = n(),
    .groups = "drop"
  )

calibration_plot <- ggplot(
  calibration_data,
  aes(
    x = Mean_Predicted,
    y = Observed_Churn,
    colour = Model
  )
) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed",
    colour = "grey50"
  ) +
  geom_line(linewidth = 1) +
  geom_point(aes(size = Observations), alpha = 0.8) +
  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  labs(
    title = "Model Calibration Comparison",
    x = "Mean Predicted Churn Probability",
    y = "Observed Churn Proportion",
    colour = "Model",
    size = "Observations"
  ) +
  theme_minimal() +
  theme(legend.position = "bottom")

print(calibration_plot)

ggsave(
  "figures/model_calibration_comparison.png",
  calibration_plot,
  width = 9,
  height = 8,
  dpi = 300
)

write.csv(
  calibration_data,
  "results/model_calibration_comparison.csv",
  row.names = FALSE
)

# Brier Score and Log Loss

probability_metrics <- final_comparison %>%
  select(Model, Brier, Log_Loss) %>%
  arrange(Brier)

probability_metrics

probability_plot <- probability_metrics %>%
  pivot_longer(
    cols = c(Brier, Log_Loss),
    names_to = "Metric",
    values_to = "Value"
  ) %>%
  ggplot(aes(x = reorder(Model, Value), y = Value, fill = Model)) +
  geom_col(width = 0.7) +
  geom_text(
    aes(label = sprintf("%.4f", Value)),
    hjust = -0.1,
    size = 3
  ) +
  facet_wrap(~ Metric, scales = "free_x") +
  scale_y_continuous(expand = expansion(mult = c(0, 0.2))) +
  coord_flip() +
  labs(
    title = "Probability Prediction Performance",
    subtitle = "Lower values indicate better performance",
    x = NULL,
    y = "Score"
  ) +
  theme_minimal() +
  theme(legend.position = "none")

print(probability_plot)

ggsave(
  "figures/model_probability_metrics.png",
  probability_plot,
  width = 11,
  height = 5,
  dpi = 300
)

# ============================================================
# 7.13 Grouped Bootstrap Confidence Intervals
# ============================================================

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

test_profile <- do.call(
  paste,
  c(test[predictors], sep = "|")
)

profile_groups <- split(
  seq_len(nrow(test)),
  test_profile
)

set.seed(123)

B <- 1000

bootstrap_metrics <- c(
  "ROC_AUC",
  "PR_AUC",
  "Accuracy",
  "Sensitivity",
  "Specificity",
  "Precision",
  "F1",
  "Brier"
)

bootstrap_results <- array(
  NA_real_,
  dim = c(B, length(model_names), length(bootstrap_metrics)),
  dimnames = list(
    NULL,
    model_names,
    bootstrap_metrics
  )
)

for (b in seq_len(B)) {
  
  sampled_groups <- sample(
    seq_along(profile_groups),
    size = length(profile_groups),
    replace = TRUE
  )
  
  idx <- unlist(
    profile_groups[sampled_groups],
    use.names = FALSE
  )
  
  actual_b <- actual[idx]
  
  if (length(unique(actual_b)) < 2) next
  
  for (model in model_names) {
    
    pred <- prediction_list[[model]]
    
    result <- evaluate_model(
      actual = actual_b,
      predicted = pred$Predicted_Optimised[idx],
      probability = pred$Probability[idx]
    )
    
    bootstrap_results[b, model, ] <- as.numeric(
      unlist(result[1, bootstrap_metrics])
    )
  }
}

bootstrap_ci <- bind_rows(
  lapply(model_names, function(model) {
    
    bind_rows(
      lapply(bootstrap_metrics, function(metric) {
        
        values <- bootstrap_results[, model, metric]
        
        data.frame(
          Model = model,
          Metric = metric,
          Estimate = optimised_results[
            optimised_results$Model == model,
            metric,
            drop = TRUE
          ][[1]],
          Bootstrap_SE = sd(values, na.rm = TRUE),
          Lower_95 = quantile(
            values, 0.025,
            na.rm = TRUE,
            names = FALSE
          ),
          Upper_95 = quantile(
            values, 0.975,
            na.rm = TRUE,
            names = FALSE
          ),
          Valid_Replicates = sum(is.finite(values))
        )
      })
    )
  })
)

bootstrap_ci

write.csv(
  bootstrap_ci,
  "results/model_bootstrap_confidence_intervals.csv",
  row.names = FALSE
)

saveRDS(
  bootstrap_results,
  "results/model_bootstrap_results.rds"
)

# ============================================================
# 7.14 Confidence Interval Visualisation
# ============================================================

ci_plot <- bootstrap_ci %>%
  filter(Metric %in% c("ROC_AUC", "PR_AUC", "F1")) %>%
  ggplot(
    aes(
      x = Model,
      y = Estimate,
      colour = Model
    )
  ) +
  geom_point(size = 3) +
  geom_errorbar(
    aes(ymin = Lower_95, ymax = Upper_95),
    width = 0.15,
    linewidth = 0.8
  ) +
  facet_wrap(~ Metric) +
  coord_flip() +
  labs(
    title = "Model Performance with 95% Confidence Intervals",
    subtitle = "Grouped bootstrap with 1,000 replications",
    x = NULL,
    y = "Performance"
  ) +
  theme_minimal() +
  theme(legend.position = "none")

print(ci_plot)

ggsave(
  "figures/model_confidence_intervals.png",
  ci_plot,
  width = 12,
  height = 5,
  dpi = 300
)

# ============================================================
# 7.15 Pairwise Model Comparison
# ============================================================

model_pairs <- combn(
  model_names,
  2,
  simplify = FALSE
)

comparison_metrics <- c("ROC_AUC", "PR_AUC", "F1")

pairwise_results <- bind_rows(
  lapply(model_pairs, function(pair) {
    
    bind_rows(
      lapply(comparison_metrics, function(metric) {
        
        model_1 <- pair[1]
        model_2 <- pair[2]
        
        bootstrap_difference <-
          bootstrap_results[, model_1, metric] -
          bootstrap_results[, model_2, metric]
        
        observed_difference <-
          optimised_results[[metric]][
            optimised_results$Model == model_1
          ] -
          optimised_results[[metric]][
            optimised_results$Model == model_2
          ]
        
        lower <- quantile(
          bootstrap_difference,
          0.025,
          na.rm = TRUE,
          names = FALSE
        )
        
        upper <- quantile(
          bootstrap_difference,
          0.975,
          na.rm = TRUE,
          names = FALSE
        )
        
        data.frame(
          Model_1 = model_1,
          Model_2 = model_2,
          Metric = metric,
          Difference = observed_difference,
          Lower_95 = lower,
          Upper_95 = upper,
          CI_Excludes_Zero = lower > 0 | upper < 0,
          Direction = case_when(
            lower > 0 ~ model_1,
            upper < 0 ~ model_2,
            TRUE ~ "Inconclusive"
          )
        )
      })
    )
  })
)

# Exploratory pairwise intervals; no multiplicity adjustment

pairwise_results

write.csv(
  pairwise_results,
  "results/pairwise_model_comparison.csv",
  row.names = FALSE
)

# ============================================================
# 7.16 Misclassification Analysis
# ============================================================

error_analysis <- all_predictions %>%
  mutate(
    Classification = case_when(
      Actual == "Yes" & Predicted_Optimised == "Yes" ~
        "True Positive",
      Actual == "No" & Predicted_Optimised == "No" ~
        "True Negative",
      Actual == "No" & Predicted_Optimised == "Yes" ~
        "False Positive",
      Actual == "Yes" & Predicted_Optimised == "No" ~
        "False Negative"
    )
  ) %>%
  count(Model, Classification) %>%
  group_by(Model) %>%
  mutate(Proportion = n / sum(n)) %>%
  ungroup()

error_analysis

write.csv(
  error_analysis,
  "results/model_error_analysis.csv",
  row.names = FALSE
)

error_plot <- optimised_results %>%
  select(Model, FP, FN) %>%
  pivot_longer(
    cols = c(FP, FN),
    names_to = "Error_Type",
    values_to = "Count"
  ) %>%
  mutate(
    Error_Type = recode(
      Error_Type,
      FP = "False Positive",
      FN = "False Negative"
    )
  ) %>%
  ggplot(
    aes(x = Model, y = Count, fill = Error_Type)
  ) +
  geom_col(
    position = position_dodge(width = 0.8),
    width = 0.7
  ) +
  geom_text(
    aes(label = Count),
    position = position_dodge(width = 0.8),
    vjust = -0.4
  ) +
  scale_y_continuous(
    expand = expansion(mult = c(0, 0.15))
  ) +
  labs(
    title = "False Positive and False Negative Comparison",
    x = NULL,
    y = "Number of Misclassifications",
    fill = "Error Type"
  ) +
  theme_minimal() +
  theme(
    axis.text.x = element_text(angle = 15, hjust = 1),
    legend.position = "bottom"
  )

print(error_plot)

ggsave(
  "figures/model_misclassification_comparison.png",
  error_plot,
  width = 10,
  height = 6,
  dpi = 300
)

# ============================================================
# 7.17 Prediction Agreement Across Models
# ============================================================

agreement_predictions <- data.frame(
  Observation = seq_len(nrow(test)),
  Actual = actual,
  GLM = glm_predictions$Predicted_Optimised,
  SVM = svm_predictions$Predicted_Optimised,
  DNN = dnn_predictions$Predicted_Optimised,
  RF = rf_predictions$Predicted_Optimised
)

correct_matrix <- sapply(
  agreement_predictions[c("GLM", "SVM", "DNN", "RF")],
  function(predicted) {
    as.character(predicted) == as.character(actual)
  }
)

agreement_predictions$Correct_Models <- rowSums(correct_matrix)

agreement_summary <- agreement_predictions %>%
  count(Correct_Models) %>%
  complete(Correct_Models = 0:4, fill = list(n = 0)) %>%
  mutate(Proportion = n / sum(n))

agreement_summary

agreement_matrix <- outer(
  c("GLM", "SVM", "DNN", "RF"),
  c("GLM", "SVM", "DNN", "RF"),
  Vectorize(function(m1, m2) {
    mean(
      as.character(agreement_predictions[[m1]]) ==
        as.character(agreement_predictions[[m2]])
    )
  })
)

dimnames(agreement_matrix) <- list(
  c("GLM", "SVM", "DNN", "RF"),
  c("GLM", "SVM", "DNN", "RF")
)

agreement_matrix

write.csv(
  agreement_matrix,
  "results/model_prediction_agreement.csv"
)

write.csv(
  agreement_summary,
  "results/model_agreement_summary.csv",
  row.names = FALSE
)

# Observations misclassified by all four models

common_error_indices <- which(
  agreement_predictions$Correct_Models == 0
)

common_errors <- cbind(
  agreement_predictions[common_error_indices, ],
  test[common_error_indices, predictors, drop = FALSE]
)

common_errors

write.csv(
  common_errors,
  "results/common_misclassified_observations.csv",
  row.names = FALSE
)

# ============================================================
# 7.18 Subgroup Error Analysis
# ============================================================

subgroup_variables <- c(
  "age_group",
  "tariff_plan",
  "status",
  "complains"
)

subgroup_results <- bind_rows(
  lapply(model_names, function(model) {
    
    pred <- prediction_list[[model]]
    
    analysis_data <- test %>%
      mutate(
        Actual = actual,
        Predicted = factor(
          pred$Predicted_Optimised,
          levels = c("No", "Yes")
        )
      )
    
    bind_rows(
      lapply(subgroup_variables, function(variable) {
        
        analysis_data %>%
          group_by(Subgroup = as.character(.data[[variable]])) %>%
          summarise(
            Observations = n(),
            Churn_Rate = mean(Actual == "Yes"),
            Accuracy = mean(Actual == Predicted),
            TP = sum(Actual == "Yes" & Predicted == "Yes"),
            TN = sum(Actual == "No" & Predicted == "No"),
            FP = sum(Actual == "No" & Predicted == "Yes"),
            FN = sum(Actual == "Yes" & Predicted == "No"),
            .groups = "drop"
          ) %>%
          mutate(
            Model = model,
            Variable = variable,
            Sensitivity = ifelse(
              TP + FN > 0, TP / (TP + FN), NA_real_
            ),
            Specificity = ifelse(
              TN + FP > 0, TN / (TN + FP), NA_real_
            ),
            Precision = ifelse(
              TP + FP > 0, TP / (TP + FP), NA_real_
            ),
            F1 = ifelse(
              2 * TP + FP + FN > 0,
              2 * TP / (2 * TP + FP + FN),
              NA_real_
            ),
            .before = 1
          )
      })
    )
  })
)

subgroup_results

write.csv(
  subgroup_results,
  "results/model_subgroup_analysis.csv",
  row.names = FALSE
)

# ============================================================
# 7.19 Cost-Sensitive Performance Comparison
# ============================================================

# Assumed hypothetical cost ratios, not actual financial costs

cost_ratios <- c(1, 2, 5, 10, 20)

cost_comparison <- tidyr::crossing(
  optimised_results %>% select(Model, FP, FN),
  FN_Cost = cost_ratios
) %>%
  mutate(
    FP_Cost = 1,
    Total_Cost = FP * FP_Cost + FN * FN_Cost,
    Average_Cost = Total_Cost / nrow(test)
  )

cost_comparison

cost_plot <- ggplot(
  cost_comparison,
  aes(x = FN_Cost, y = Total_Cost, colour = Model)
) +
  geom_line(linewidth = 1.1) +
  geom_point(size = 2.5) +
  scale_x_continuous(breaks = cost_ratios) +
  labs(
    title = "Hypothetical Misclassification Cost Comparison",
    subtitle = "False positive cost fixed at one unit",
    x = "False Negative Cost",
    y = "Total Misclassification Cost",
    colour = "Model"
  ) +
  theme_minimal() +
  theme(legend.position = "bottom")

print(cost_plot)

ggsave(
  "figures/model_cost_comparison.png",
  cost_plot,
  width = 9,
  height = 6,
  dpi = 300
)

write.csv(
  cost_comparison,
  "results/model_cost_comparison.csv",
  row.names = FALSE
)

# ============================================================
# 7.20 Overall Model Ranking
# ============================================================

# PR-AUC chosen as the primary metric for class imbalance.
# Test-set rankings are descriptive, not independent validation
# of a model subsequently selected using these rankings.

model_ranking <- optimised_results %>%
  mutate(
    PR_AUC_Rank = min_rank(desc(PR_AUC)),
    ROC_AUC_Rank = min_rank(desc(ROC_AUC)),
    Accuracy_Rank = min_rank(desc(Accuracy)),
    Sensitivity_Rank = min_rank(desc(Sensitivity)),
    Precision_Rank = min_rank(desc(Precision)),
    F1_Rank = min_rank(desc(F1)),
    Brier_Rank = min_rank(Brier),
    MCC_Rank = min_rank(desc(MCC))
  ) %>%
  select(
    Model,
    PR_AUC_Rank,
    ROC_AUC_Rank,
    Accuracy_Rank,
    Sensitivity_Rank,
    Precision_Rank,
    F1_Rank,
    Brier_Rank,
    MCC_Rank
  ) %>%
  arrange(PR_AUC_Rank, F1_Rank)

model_ranking

write.csv(
  model_ranking,
  "results/model_ranking.csv",
  row.names = FALSE
)

best_observed_models <- data.frame(
  Criterion = c(
    "Highest PR-AUC",
    "Highest ROC-AUC",
    "Highest Accuracy",
    "Highest Sensitivity",
    "Highest Specificity",
    "Highest Precision",
    "Highest F1",
    "Highest Balanced Accuracy",
    "Lowest Brier Score",
    "Lowest Log Loss",
    "Highest MCC"
  ),
  Model = c(
    optimised_results$Model[which.max(optimised_results$PR_AUC)],
    optimised_results$Model[which.max(optimised_results$ROC_AUC)],
    optimised_results$Model[which.max(optimised_results$Accuracy)],
    optimised_results$Model[which.max(optimised_results$Sensitivity)],
    optimised_results$Model[which.max(optimised_results$Specificity)],
    optimised_results$Model[which.max(optimised_results$Precision)],
    optimised_results$Model[which.max(optimised_results$F1)],
    optimised_results$Model[
      which.max(optimised_results$Balanced_Accuracy)
    ],
    optimised_results$Model[which.min(optimised_results$Brier)],
    optimised_results$Model[which.min(optimised_results$Log_Loss)],
    optimised_results$Model[which.max(optimised_results$MCC)]
  )
)

best_observed_models

write.csv(
  best_observed_models,
  "results/best_models_by_metric.csv",
  row.names = FALSE
)

# ============================================================
# 7.21 Final Report Table
# ============================================================

report_table <- final_comparison %>%
  select(
    Model,
    Threshold,
    ROC_AUC,
    PR_AUC,
    Accuracy,
    Sensitivity,
    Specificity,
    Precision,
    F1,
    Balanced_Accuracy,
    Brier,
    MCC
  ) %>%
  mutate(
    across(where(is.numeric), ~ round(.x, 4))
  )

print(report_table, width = Inf)

knitr::kable(
  report_table,
  caption = paste(
    "Comparison of classification models",
    "on the common held-out test dataset"
  )
)

write.csv(
  report_table,
  "results/final_report_table.csv",
  row.names = FALSE
)

# ============================================================
# 7.22 Save Phase 7 Outputs
# ============================================================

saveRDS(
  all_predictions,
  "results/all_model_predictions.rds"
)

saveRDS(
  list(
    Default_Results = default_results,
    Optimised_Results = optimised_results,
    Final_Comparison = final_comparison,
    Threshold_Comparison = threshold_comparison,
    Threshold_Effect = threshold_effect,
    Bootstrap_CI = bootstrap_ci,
    Pairwise_Results = pairwise_results,
    Calibration = calibration_data,
    Error_Analysis = error_analysis,
    Subgroup_Analysis = subgroup_results,
    Agreement_Matrix = agreement_matrix,
    Cost_Comparison = cost_comparison,
    Model_Ranking = model_ranking,
    Best_Observed_Models = best_observed_models,
    Report_Table = report_table
  ),
  "results/phase7_results.rds"
)

capture.output(
  sessionInfo(),
  file = "results/phase7_session_info.txt"
)

# ============================================================
# 7.23 Final Output
# ============================================================

cat("\nFINAL MODEL COMPARISON\n")
print(report_table, width = Inf)

cat("\nMODEL RANKING\n")
print(model_ranking, width = Inf)

cat("\nBEST OBSERVED MODELS BY METRIC\n")
print(best_observed_models)

cat("\nPHASE 7 COMPLETED\n")