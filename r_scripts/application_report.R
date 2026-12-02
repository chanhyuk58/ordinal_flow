library(here)
library(ggplot2)
library(dplyr)
library(tidyr)

dir.create(here("figures"), recursive = TRUE, showWarnings = FALSE)
dir.create(here("tables"), recursive = TRUE, showWarnings = FALSE)

# Okabe-Ito color palette for Colorblind safety
okabe_ito <- c(
  "empirical"          = "#999999",  # Gray
  "oprobit"            = "#E69F00",  # Orange
  "ologit"             = "#56B4E9",  # Sky Blue
  "structured flow"    = "#009E73",  # Bluish Green
  "structured flow dz" = "#F0E442",  # Yellow
  "model_free flow"    = "#CC79A7",  # Reddish Purple
  "shrink flow"        = "#D55E00"   # Vermillion
)

model_labels <- c(
  "empirical"          = "Empirical",
  "oprobit"            = "Ordered Probit",
  "ologit"             = "Ordered Logit",
  "structured flow"    = "Structured Flow",
  "structured flow dz" = "Structured Flow (treatment in thresholds)",
  "model_free flow"    = "Model-Free Flow",
  "shrink flow"        = "Shrinkage Flow (CV)"
)

# =====================================================================
# Helper: LaTeX Table Generator (columns = the models present in the file, in okabe_ito order)
# =====================================================================
export_latex_table <- function(data_path, output_filename, J, title_label, empirical_label = "Empirical") {
  df_raw <- read.csv(data_path)
  models <- intersect(names(okabe_ito), unique(df_raw$model))
  labs_tab <- model_labels[models]
  labs_tab["empirical"] <- empirical_label

  df_wide <- df_raw %>%
    filter(model %in% models) %>%
    mutate(formatted = sprintf("%.3f (%.3f)", estimate, se)) %>%
    select(model, metric, index, formatted) %>%
    pivot_wider(names_from = model, values_from = formatted)

  cells <- function(row) paste(sapply(models, function(m) row[[m]]), collapse = " & ")
  rows_wasserstein <- df_wide %>% filter(metric == "wasserstein_unit")
  rows_category <- df_wide %>% filter(metric == "category_effect") %>% arrange(index)
  rows_cum_ge <- df_wide %>% filter(metric == "cum_ge_effect") %>% arrange(index)
  ncol <- length(models) + 1

  latex <- c(
    "\\begin{table}[htbp]",
    "\\centering",
    sprintf("\\caption{Empirical Application Estimates: %s}", title_label),
    sprintf("\\label{tab:%s}", gsub(".tex", "", output_filename)),
    "\\small",
    sprintf("\\resizebox{\\textwidth}{!}{\\begin{tabular}{l%s}", strrep("c", length(models))),
    "\\toprule",
    paste0("\\textbf{Metric / Category} & ",
           paste(sprintf("\\textbf{%s}", labs_tab), collapse = " & "), " \\\\"),
    "\\midrule",
    sprintf("Wasserstein Unit & %s \\\\", cells(rows_wasserstein[1, ])),
    "\\midrule",
    sprintf("\\multicolumn{%d}{l}{\\textit{Category Effects (AME)}} \\\\", ncol)
  )
  for (i in seq_len(nrow(rows_category))) {
    latex <- c(latex, sprintf("  Category %d & %s \\\\", rows_category$index[i], cells(rows_category[i, ])))
  }
  latex <- c(latex, "\\midrule",
             sprintf("\\multicolumn{%d}{l}{\\textit{Cumulative Generalization Effects (CGE)}} \\\\", ncol))
  for (i in seq_len(nrow(rows_cum_ge))) {
    latex <- c(latex, sprintf("  P(Y $\\ge$ %d) & %s \\\\", rows_cum_ge$index[i], cells(rows_cum_ge[i, ])))
  }
  latex <- c(latex, "\\bottomrule", "\\end{tabular}}", "\\end{table}")
  writeLines(latex, here("tables", output_filename))
}

# =====================================================================
# Helper: Pointrange Plot Generator
# =====================================================================

export_empirical_figure <- function(data_path, output_filename, index_label = NA) {
  df_raw <- read.csv(data_path)
  
  df_plot <- df_raw %>%
    filter(metric == "category_effect")
  
  if (all(is.na(index_label))) {
    # Fallback to default Category 1, Category 2, etc.
    df_plot <- df_plot %>%
      mutate(index_label = factor(paste("Category", index), 
                                  levels = paste("Category", sort(unique(index)))))
  } else {
    # Map the numerical index directly to your custom character vector
    df_plot <- df_plot %>%
      mutate(index_label = factor(index_label[index], levels = index_label))
  }
  
  # percentile bootstrap CIs when available (lo/hi), else normal intervals from the bootstrap SE
  has_pct <- all(c("lo", "hi") %in% names(df_plot))
  df_plot <- df_plot %>%
    filter(model %in% names(okabe_ito)) %>%
    mutate(
      ymin = if (has_pct) lo else estimate - 1.96 * se,
      ymax = if (has_pct) hi else estimate + 1.96 * se,
      model = factor(model, levels = intersect(names(okabe_ito), unique(model)))
    )
  
  p <- ggplot(df_plot, aes(x = model, y = estimate, color = model)) +
    # Thin dotted line for 0 baseline
    geom_hline(yintercept = 0, linetype = "dotted", color = "gray60", linewidth = 0.5) +
    
    # Dodged pointranges with slight offsets to prevent overlapping error bars
    geom_pointrange(aes(ymin = ymin, ymax = ymax), position = position_dodge(width = 0.5), linewidth = 0.8, size = 0.6) +
    facet_wrap(~ index_label, nrow = 1) +
    scale_color_manual(values = okabe_ito, labels = model_labels) +
    scale_x_discrete(labels = NULL, breaks = NULL) +  # Hide x axis labels since legend describes them
    labs(
      x = NULL,
      y = "Estimated Treatment Effect"
    ) +
    theme_classic(base_size = 12) +
    theme(
      strip.background = element_rect(fill = "#F5F5F2", color = NA),
      strip.text = element_text(face = "bold", size = 10),
      legend.position = "bottom",
      legend.title = element_blank(),
      panel.grid.major.y = element_line(color = "#EAEAEA", linewidth = 0.3)
    )
  
  ggsave(here("figures", output_filename), plot = p, width = 11, height = 4, device = "pdf")
}

# =====================================================================
# Run Processors
# =====================================================================
print("Processing Tomz (2020) outputs...")
export_latex_table(here("replication_results", "tomz_results.csv"), "table_tomz_empirical.tex", J = 5, "Support for Strike (Tomz 2020)")
tomz_index = c("Strongly Disagree", "Disagree", "Neigher", "Agree", "Strongly Agree")
export_empirical_figure(here("replication_results", "tomz_results.csv"), "fig_tomz_empirical.pdf", tomz_index)

print("Processing Muzzling (Conroy-Krutz 2025) outputs...")
if (file.exists(here("replication_results", "muzzling_results.csv"))) {
  export_latex_table(here("replication_results", "muzzling_results.csv"), "table_muzzling_empirical.tex", J = 5,
                     "Support for Punishing the Outlet, Hate Speech vs. Not Paying Taxes (Conroy-Krutz 2025)",
                     empirical_label = "AMCE (LPM)")
}

print("\nProcessing Mattingly (2023a) outputs (not re-run; kept as is)...")
export_latex_table(here("replication_results", "mattingly_results.csv"), "table_mattingly_empirical.tex", J = 6, "Support for Political Model (Mattingly 2023a)")
mattingly_index = c("Strongly Prefer US", "Prefer US", "Somewhat Prefer US", "Somewhat Prefer China", "Prefer China", "Strongly Prefer China")
export_empirical_figure(here("replication_results", "mattingly_results.csv"), "fig_mattingly_empirical.pdf", mattingly_index)

print("\nAll figures and LaTeX tables successfully written to 'figures/' and 'tables/' directories.")
