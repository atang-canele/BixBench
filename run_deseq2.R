suppressPackageStartupMessages(library(DESeq2))
suppressPackageStartupMessages(library(readxl))

counts <- read.table("data/capsules/CapsuleFolder-33b801bb-9b47-4a0a-9314-05325c82fde7/Issy_ASXL1_blood_featureCounts_GeneTable_final.txt",
                     header=TRUE, sep="", row.names=1, check.names=FALSE)
coldata <- read_excel("data/capsules/CapsuleFolder-33b801bb-9b47-4a0a-9314-05325c82fde7/Issy_ASXL1_blood_coldata_gender.xlsx")

counts <- counts[, coldata$sample]
coldata <- as.data.frame(coldata)
rownames(coldata) <- coldata$sample
coldata$condition <- factor(coldata$condition, levels=c("Control", "ASXL1"))
cat("Counts dim:", dim(counts), "\n")

keep <- rowSums(counts >= 10) >= 2
counts <- counts[keep, ]
cat("Genes after filter:", sum(keep), "\n")

dds <- DESeqDataSetFromMatrix(countData=counts, colData=coldata, design=~condition)
dds <- DESeq(dds, quiet=TRUE)
cat("DESeq2 complete\n")

res <- results(dds, contrast=c("condition", "ASXL1", "Control"))
res_df <- as.data.frame(res)
cat("Total genes tested:", nrow(res_df), "\n")

sig <- res_df[which(res_df$padj < 0.05 & !is.na(res_df$padj)), ]
cat("Significant DEGs (padj < 0.05):", nrow(sig), "\n")

write.csv(res_df, "deseq2_full_results.csv")
write.csv(data.frame(gene_id=rownames(sig)), "deg_list.csv", row.names=FALSE)
cat("Results saved\n")