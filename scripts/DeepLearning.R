library(keras3)
library(tensorflow)
library(dplyr)
library(ggplot2)
library(pROC)
library(PRROC)

set.seed(123)
tensorflow::tf$keras$utils$set_random_seed(123L)

dir.create("models", showWarnings = FALSE)
dir.create("results", showWarnings = FALSE)

# 5.1 Load processed data -------------------------------------

train <- readRDS("data/processed/train.rds")
test <- readRDS("data/processed/test.rds")
fold_groups <- readRDS("data/processed/cv_folds.rds")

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

train$profile <- do.call(
  paste, c(train[predictors], sep = "|")
)

fold_id <- fold_groups$fold[
  match(train$profile, fold_groups$profile)
]

stopifnot(!anyNA(fold_id))

table(fold_id)
table(train$churn)
table(test$churn)


# 5.2 Prepare input matrices ----------------------------------

for (variable in predictors) {
  if (is.character(train[[variable]]) ||
      is.factor(train[[variable]])) {
    
    train[[variable]] <- factor(train[[variable]])
    
    test[[variable]] <- factor(
      test[[variable]],
      levels = levels(train[[variable]])
    )
  }
}

dnn_formula <- reformulate(predictors)

x_train <- model.matrix(
  dnn_formula,
  data = train
)[, -1, drop = FALSE]

x_test <- model.matrix(
  dnn_formula,
  data = test
)[, -1, drop = FALSE]

y_train <- as.integer(train$churn == "Yes")
y_test <- as.integer(test$churn == "Yes")

stopifnot(
  identical(colnames(x_train), colnames(x_test)),
  nrow(x_train) == length(y_train),
  nrow(x_test) == length(y_test),
  !anyNA(x_train),
  !anyNA(x_test)
)

dim(x_train)
dim(x_test)


# 5.3 Standardisation functions -------------------------------

fit_scaler <- function(x) {
  
  centre <- colMeans(x)
  scale <- apply(x, 2, sd)
  
  scale[scale == 0 | is.na(scale)] <- 1
  
  list(
    centre = centre,
    scale = scale
  )
}

apply_scaler <- function(x, scaler) {
  
  x <- sweep(x, 2, scaler$centre, "-")
  x <- sweep(x, 2, scaler$scale, "/")
  
  return(x)
}


# 5.4 Evaluation functions ------------------------------------

calculate_auc <- function(actual, probability) {
  
  as.numeric(
    pROC::auc(
      pROC::roc(
        response = actual,
        predictor = probability,
        levels = c(0, 1),
        direction = "<",
        quiet = TRUE
      )
    )
  )
}

calculate_pr_auc <- function(actual, probability) {
  
  PRROC::pr.curve(
    scores.class0 = probability[actual == 1],
    scores.class1 = probability[actual == 0],
    curve = FALSE
  )$auc.integral
}

safe_divide <- function(a, b) {
  if (b == 0) return(0)
  a / b
}

calculate_metrics <- function(actual, probability,
                              threshold = 0.5) {
  
  predicted <- ifelse(probability >= threshold, 1, 0)
  
  TP <- sum(actual == 1 & predicted == 1)
  TN <- sum(actual == 0 & predicted == 0)
  FP <- sum(actual == 0 & predicted == 1)
  FN <- sum(actual == 1 & predicted == 0)
  
  accuracy <- safe_divide(TP + TN, length(actual))
  sensitivity <- safe_divide(TP, TP + FN)
  specificity <- safe_divide(TN, TN + FP)
  precision <- safe_divide(TP, TP + FP)
  
  f1 <- safe_divide(
    2 * precision * sensitivity,
    precision + sensitivity
  )
  
  data.frame(
    Threshold = threshold,
    Accuracy = accuracy,
    Sensitivity = sensitivity,
    Specificity = specificity,
    Precision = precision,
    F1 = f1,
    ROC_AUC = calculate_auc(actual, probability),
    PR_AUC = calculate_pr_auc(actual, probability),
    Brier = mean((actual - probability)^2),
    Error_Rate = 1 - accuracy
  )
}


# 5.5 Construct neural network --------------------------------

build_dnn <- function(input_dim,
                      units = 32,
                      dropout_rate = 0.2,
                      learning_rate = 0.001) {
  
  model <- keras_model_sequential(
    input_shape = c(input_dim)
  ) %>%
    layer_dense(
      units = units,
      activation = "relu"
    ) %>%
    layer_dropout(
      rate = dropout_rate
    ) %>%
    layer_dense(
      units = as.integer(units / 2),
      activation = "relu"
    ) %>%
    layer_dropout(
      rate = dropout_rate
    ) %>%
    layer_dense(
      units = 1,
      activation = "sigmoid"
    )
  
  model %>% compile(
    optimizer = optimizer_adam(
      learning_rate = learning_rate
    ),
    loss = "binary_crossentropy",
    metrics = c("accuracy")
  )
  
  return(model)
}


# 5.6 Hyperparameter grid -------------------------------------

dnn_grid <- expand.grid(
  units = c(32, 64),
  epochs = c(50, 100),
  dropout_rate = 0.2,
  learning_rate = 0.001,
  batch_size = 32
)

dnn_grid$Model_ID <- seq_len(nrow(dnn_grid))

print(dnn_grid)


# 5.7 Grouped five-fold cross-validation -----------------------

dnn_cv_results <- list()
dnn_cv_predictions <- list()

counter <- 1

for (i in seq_len(nrow(dnn_grid))) {
  
  parameters <- dnn_grid[i, ]
  
  for (k in sort(unique(fold_id))) {
    
    clear_session()
    
    tensorflow::tf$keras$utils$set_random_seed(
      as.integer(123 + k)
    )
    
    training_index <- which(fold_id != k)
    validation_index <- which(fold_id == k)
    
    x_cv_train <- x_train[training_index, , drop = FALSE]
    x_cv_valid <- x_train[validation_index, , drop = FALSE]
    
    y_cv_train <- y_train[training_index]
    y_cv_valid <- y_train[validation_index]
    
    scaler <- fit_scaler(x_cv_train)
    
    x_cv_train <- apply_scaler(x_cv_train, scaler)
    x_cv_valid <- apply_scaler(x_cv_valid, scaler)
    
    model <- build_dnn(
      input_dim = ncol(x_cv_train),
      units = parameters$units,
      dropout_rate = parameters$dropout_rate,
      learning_rate = parameters$learning_rate
    )
    
    history <- model %>% fit(
      x = x_cv_train,
      y = y_cv_train,
      epochs = parameters$epochs,
      batch_size = parameters$batch_size,
      verbose = 0
    )
    
    probability <- as.numeric(
      predict(model, x_cv_valid, verbose = 0)
    )
    
    metrics <- calculate_metrics(
      actual = y_cv_valid,
      probability = probability
    )
    
    dnn_cv_results[[counter]] <- cbind(
      parameters,
      Fold = k,
      metrics
    )
    
    dnn_cv_predictions[[counter]] <- data.frame(
      Model_ID = parameters$Model_ID,
      Fold = k,
      Row_ID = validation_index,
      Actual = y_cv_valid,
      Probability = probability
    )
    
    cat(
      "Model:", i,
      "| Fold:", k,
      "| ROC-AUC:", round(metrics$ROC_AUC, 4),
      "| PR-AUC:", round(metrics$PR_AUC, 4),
      "\n"
    )
    
    counter <- counter + 1
  }
}

dnn_cv_results <- bind_rows(dnn_cv_results)
dnn_cv_predictions <- bind_rows(dnn_cv_predictions)

print(dnn_cv_results)


# 5.8 Compare hyperparameters ---------------------------------

dnn_cv_summary <- dnn_cv_results %>%
  group_by(
    Model_ID,
    units,
    epochs,
    dropout_rate,
    learning_rate,
    batch_size
  ) %>%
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
    .groups = "drop"
  ) %>%
  arrange(desc(Mean_ROC_AUC), desc(Mean_PR_AUC))

print(dnn_cv_summary)

dnn_best_parameters <- dnn_cv_summary[1, ]

print(dnn_best_parameters)


# 5.9 Cross-validation plots ----------------------------------

dnn_cv_plot <- ggplot(
  dnn_cv_summary,
  aes(
    x = factor(epochs),
    y = Mean_ROC_AUC,
    colour = factor(units),
    group = factor(units)
  )
) +
  geom_line(linewidth = 1) +
  geom_point(size = 3) +
  geom_errorbar(
    aes(
      ymin = Mean_ROC_AUC - SD_ROC_AUC,
      ymax = Mean_ROC_AUC + SD_ROC_AUC
    ),
    width = 0.1
  ) +
  labs(
    title = "DNN Hyperparameter Tuning",
    x = "Number of Epochs",
    y = "Mean Cross-Validation ROC-AUC",
    colour = "Hidden Units"
  ) +
  theme_minimal()

print(dnn_cv_plot)

ggsave(
  "results/dnn_cv_plot.png",
  dnn_cv_plot,
  width = 8,
  height = 5,
  dpi = 300
)


# 5.10 Optimise classification threshold ----------------------

dnn_best_cv_predictions <- dnn_cv_predictions %>%
  filter(
    Model_ID == dnn_best_parameters$Model_ID
  ) %>%
  arrange(Row_ID)

stopifnot(
  nrow(dnn_best_cv_predictions) == nrow(train),
  !anyDuplicated(dnn_best_cv_predictions$Row_ID)
)

threshold_grid <- seq(0.01, 0.99, by = 0.01)

dnn_threshold_results <- bind_rows(
  lapply(
    threshold_grid,
    function(threshold) {
      
      calculate_metrics(
        actual = dnn_best_cv_predictions$Actual,
        probability = dnn_best_cv_predictions$Probability,
        threshold = threshold
      )
    }
  )
)

dnn_best_threshold <- dnn_threshold_results %>%
  arrange(desc(F1), desc(Sensitivity)) %>%
  slice(1) %>%
  pull(Threshold)

print(dnn_best_threshold)

dnn_threshold_plot <- ggplot(
  dnn_threshold_results,
  aes(x = Threshold)
) +
  geom_line(
    aes(y = F1, colour = "F1")
  ) +
  geom_line(
    aes(y = Sensitivity, colour = "Sensitivity")
  ) +
  geom_line(
    aes(y = Specificity, colour = "Specificity")
  ) +
  geom_line(
    aes(y = Precision, colour = "Precision")
  ) +
  geom_vline(
    xintercept = dnn_best_threshold,
    linetype = "dashed"
  ) +
  labs(
    title = "DNN Threshold Optimisation",
    x = "Classification Threshold",
    y = "Metric Value",
    colour = "Metric"
  ) +
  theme_minimal()

print(dnn_threshold_plot)

ggsave(
  "results/dnn_threshold_plot.png",
  dnn_threshold_plot,
  width = 8,
  height = 5,
  dpi = 300
)


# 5.11 Fit final deep neural network --------------------------

clear_session()

set.seed(123)

tensorflow::tf$keras$utils$set_random_seed(123L)

dnn_scaler <- fit_scaler(x_train)

x_train_scaled <- apply_scaler(
  x_train,
  dnn_scaler
)

x_test_scaled <- apply_scaler(
  x_test,
  dnn_scaler
)

dnn_final <- build_dnn(
  input_dim = ncol(x_train_scaled),
  units = dnn_best_parameters$units,
  dropout_rate = dnn_best_parameters$dropout_rate,
  learning_rate = dnn_best_parameters$learning_rate
)

summary(dnn_final)

dnn_history <- dnn_final %>% fit(
  x = x_train_scaled,
  y = y_train,
  epochs = dnn_best_parameters$epochs,
  batch_size = dnn_best_parameters$batch_size,
  verbose = 1
)


# 5.12 Training history ---------------------------------------

plot(dnn_history)

ggsave(
  "results/dnn_training_history.png",
  plot(dnn_history),
  width = 8,
  height = 5,
  dpi = 300
)


# 5.13 Test set predictions -----------------------------------

dnn_probability <- as.numeric(
  predict(
    dnn_final,
    x_test_scaled,
    verbose = 0
  )
)

dnn_predicted_default <- factor(
  ifelse(dnn_probability >= 0.5, "Yes", "No"),
  levels = c("No", "Yes")
)

dnn_predicted_optimised <- factor(
  ifelse(
    dnn_probability >= dnn_best_threshold,
    "Yes",
    "No"
  ),
  levels = c("No", "Yes")
)

dnn_predictions <- data.frame(
  Actual = test$churn,
  Probability = dnn_probability,
  Predicted_Default = dnn_predicted_default,
  Predicted_Optimised = dnn_predicted_optimised
)

head(dnn_predictions)


# 5.14 Confusion matrices -------------------------------------

dnn_confusion_default <- table(
  Actual = test$churn,
  Predicted = dnn_predicted_default
)

dnn_confusion_optimised <- table(
  Actual = test$churn,
  Predicted = dnn_predicted_optimised
)

print(dnn_confusion_default)
print(dnn_confusion_optimised)


# 5.15 Test set performance -----------------------------------

dnn_default_results <- calculate_metrics(
  actual = y_test,
  probability = dnn_probability,
  threshold = 0.5
)

dnn_optimised_results <- calculate_metrics(
  actual = y_test,
  probability = dnn_probability,
  threshold = dnn_best_threshold
)

dnn_test_results <- bind_rows(
  cbind(
    Model = "DNN",
    Method = "Default",
    dnn_default_results
  ),
  cbind(
    Model = "DNN",
    Method = "Optimised",
    dnn_optimised_results
  )
)

print(dnn_test_results)


# 5.16 ROC curve ----------------------------------------------

dnn_roc <- pROC::roc(
  response = test$churn,
  predictor = dnn_probability,
  levels = c("No", "Yes"),
  direction = "<",
  quiet = TRUE
)

dnn_roc_plot <- pROC::ggroc(
  dnn_roc,
  legacy.axes = TRUE,
  colour = "steelblue",
  linewidth = 1
) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed"
  ) +
  labs(
    title = "DNN ROC Curve",
    subtitle = paste(
      "AUC =", round(pROC::auc(dnn_roc), 4)
    ),
    x = "False Positive Rate",
    y = "True Positive Rate"
  ) +
  theme_minimal() +
  coord_equal()

print(dnn_roc_plot)

ggsave(
  "results/dnn_roc_curve.png",
  dnn_roc_plot,
  width = 6,
  height = 6,
  dpi = 300
)


# 5.17 Precision-recall curve ---------------------------------

dnn_pr <- PRROC::pr.curve(
  scores.class0 = dnn_probability[y_test == 1],
  scores.class1 = dnn_probability[y_test == 0],
  curve = TRUE
)

dnn_pr_data <- data.frame(
  Recall = dnn_pr$curve[, 1],
  Precision = dnn_pr$curve[, 2]
)

dnn_pr_plot <- ggplot(
  dnn_pr_data,
  aes(x = Recall, y = Precision)
) +
  geom_line(
    colour = "steelblue",
    linewidth = 1
  ) +
  geom_hline(
    yintercept = mean(y_test),
    linetype = "dashed"
  ) +
  labs(
    title = "DNN Precision-Recall Curve",
    subtitle = paste(
      "PR-AUC =", round(dnn_pr$auc.integral, 4)
    ),
    x = "Recall",
    y = "Precision"
  ) +
  theme_minimal() +
  coord_cartesian(
    xlim = c(0, 1),
    ylim = c(0, 1)
  )

print(dnn_pr_plot)

ggsave(
  "results/dnn_pr_curve.png",
  dnn_pr_plot,
  width = 6,
  height = 6,
  dpi = 300
)


# 5.18 Predicted probability distribution ---------------------

dnn_probability_plot <- ggplot(
  dnn_predictions,
  aes(x = Probability, fill = Actual)
) +
  geom_histogram(
    bins = 30,
    position = "identity",
    alpha = 0.5
  ) +
  geom_vline(
    xintercept = dnn_best_threshold,
    linetype = "dashed"
  ) +
  labs(
    title = "DNN Predicted Churn Probabilities",
    x = "Predicted Probability of Churn",
    y = "Frequency",
    fill = "Actual Churn"
  ) +
  theme_minimal()

print(dnn_probability_plot)

ggsave(
  "results/dnn_probability_distribution.png",
  dnn_probability_plot,
  width = 8,
  height = 5,
  dpi = 300
)


# 5.19 Save model and preprocessing objects -------------------

save_model(
  dnn_final,
  "models/dnn_final.keras"
)

saveRDS(
  dnn_scaler,
  "models/dnn_scaler.rds"
)

saveRDS(
  dnn_best_threshold,
  "models/dnn_threshold.rds"
)

saveRDS(
  dnn_best_parameters,
  "models/dnn_best_parameters.rds"
)

saveRDS(
  colnames(x_train),
  "models/dnn_features.rds"
)

saveRDS(
  dnn_history$metrics,
  "results/dnn_training_history.rds"
)


# 5.20 Save results -------------------------------------------

write.csv(
  dnn_cv_results,
  "results/dnn_cv_results.csv",
  row.names = FALSE
)

write.csv(
  dnn_cv_summary,
  "results/dnn_cv_summary.csv",
  row.names = FALSE
)

write.csv(
  dnn_best_parameters,
  "results/dnn_best_parameters.csv",
  row.names = FALSE
)

write.csv(
  dnn_threshold_results,
  "results/dnn_threshold_results.csv",
  row.names = FALSE
)

write.csv(
  dnn_test_results,
  "results/dnn_test_results.csv",
  row.names = FALSE
)

write.csv(
  dnn_predictions,
  "results/dnn_predictions.csv",
  row.names = FALSE
)

write.csv(
  dnn_confusion_default,
  "results/dnn_confusion_default.csv"
)

write.csv(
  dnn_confusion_optimised,
  "results/dnn_confusion_optimised.csv"
)

saveRDS(
  dnn_predictions,
  "results/dnn_predictions.rds"
)

saveRDS(
  dnn_cv_predictions,
  "results/dnn_cv_predictions.rds"
)

saveRDS(
  dnn_best_cv_predictions,
  "results/dnn_best_cv_predictions.rds"
)


# 5.21 Final output -------------------------------------------

print(dnn_best_parameters)
print(dnn_best_threshold)
print(dnn_confusion_default)
print(dnn_confusion_optimised)
print(dnn_test_results)

# Code has not been executed against the local project data.