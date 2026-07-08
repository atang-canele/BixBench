suppressPackageStartupMessages(library(clusterProfiler))
suppressPackageStartupMessages(library(org.Hs.eg.db))

deg_df <- read.csv("deg_list.csv")
sig_ids <- gsub("\\..*$", "", deg_df$gene_id)
full <- read.csv("deseq2_full_results.csv")
bg_ids <- gsub("\\..*$", "", full$X)

sig_entrez <- bitr(sig_ids, fromType="ENSEMBL", toType="ENTREZID", OrgDb="org.Hs.eg.db")
bg_entrez <- bitr(unique(bg_ids), fromType="ENSEMBL", toType="ENTREZID", OrgDb="org.Hs.eg.db")
cat("DEGs mapped to ENTREZ:", nrow(sig_entrez), "\n")
cat("Background mapped to ENTREZ:", nrow(bg_entrez), "\n")

ego <- enrichGO(
  gene = sig_entrez$ENTREZID,
  universe = bg_entrez$ENTREZID,
  OrgDb = org.Hs.eg.db,
  ont = "BP",
  pAdjustMethod = "BH",
  pvalueCutoff = 1,
  qvalueCutoff = 1,
  readable = TRUE
)
cat("enrichGO total terms:", nrow(ego), "\n")

df_all <- as.data.frame(ego)
write.csv(df_all, "ego_full_results.csv", row.names=FALSE)

target <- "regulation of T cell activation"
idx <- which(df_all$Description == target)
if (length(idx) > 0) {
  cat(sprintf('"%s" in original: pvalue=%.8f, padj=%.8f\n', target, df_all$pvalue[idx[1]], df_all$p.adjust[idx[1]]))
}

# Filter to significant terms for simplification
sig_idx <- which(ego@result$p.adjust < 0.05)
ego_sig <- new("enrichResult",
  result = ego@result[sig_idx, ],
  pvalueCutoff = 0.05,
  pAdjustMethod = "BH",
  qvalueCutoff = 0.2,
  organism = "human",
  ontology = "BP",
  gene = ego@gene,
  keytype = "ENTREZID",
  universe = ego@universe,
  gene2Symbol = ego@gene2Symbol,
  geneSets = ego@geneSets[ego@result$ID[sig_idx]],
  readable = TRUE
)
cat("Significant terms:", nrow(ego_sig), "\n")

cat("Simplifying...\n")
ego_sim <- simplify(ego_sig, cutoff=0.7, by="p.adjust", select_fun=min)
df_sim <- as.data.frame(ego_sim)
cat("Simplified terms:", nrow(df_sim), "\n")

idx_sim <- which(df_sim$Description == target)
if (length(idx_sim) > 0) {
  pa <- df_sim$p.adjust[idx_sim[1]]
  cat(sprintf('"%s" IN SIMPLIFIED: padj=%.10f\n', target, pa))
  cat(sprintf("Rounded to 4dp: %.4f\n", pa))
} else {
  cat(sprintf('"%s" NOT in simplified results\n', target))
}

cat("\nAll simplified terms with 'T cell' or 'activation':\n")
for (i in 1:nrow(df_sim)) {
  d <- df_sim$Description[i]
  if (grepl("T cell|activation", d, ignore.case=TRUE)) {
    cat(sprintf("  %s | p=%.6f | padj=%.6f\n", d, df_sim$pvalue[i], df_sim$p.adjust[i]))
  }
}

cat("\nTop 30 simplified terms:\n")
for (i in 1:min(30, nrow(df_sim))) {
  cat(sprintf("  %s | padj=%.6f\n", df_sim$Description[i], df_sim$p.adjust[i]))
}

write.csv(df_sim, "ego_simplified_results.csv", row.names=FALSE)
cat("\nResults saved\n")