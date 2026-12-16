# Logistic mixed model with crossed random intercepts for problem and learner,
# comparing EDD with a baseline on the PyMETA test split.
#   Rscript scripts/mixed_model.R <test_split_with_learners.csv> <pred_edd.csv> <pred_base.csv> <en|zh>
# The first file needs the columns submission_id, problem_id, learner_id, gold_label
# (learner identifiers come from the PyMETA split file).
suppressPackageStartupMessages(library(lme4))

args <- commandArgs(trailingOnly = TRUE)
split <- read.csv(args[1])
edd <- read.csv(args[2])
base <- read.csv(args[3])
lang <- if (length(args) >= 4) args[4] else "en"
col <- paste0("pred_", lang)

long <- rbind(
  data.frame(merge(split, edd[, c("submission_id", col)], by = "submission_id"), configuration = "edd"),
  data.frame(merge(split, base[, c("submission_id", col)], by = "submission_id"), configuration = "baseline")
)
long$correct <- as.integer(long[[col]] == long$gold_label)
long$configuration <- relevel(factor(long$configuration), ref = "baseline")

fit <- glmer(correct ~ configuration + (1 | problem_id) + (1 | learner_id),
             data = long, family = binomial,
             control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5)))
print(summary(fit)$coefficients)
