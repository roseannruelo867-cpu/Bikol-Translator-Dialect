# Clean start for repeatable training. Keep the adapter/model in float32; this is more stable than fp16 for this small low-resource corpus.
os.makedirs(TRAIN_OUTPUT_DIR, exist_ok=True)

# Verify that the tokenized dataset contains real target tokens.
assert len(train_tok) > 0 and len(val_tok) > 0, "Training/validation dataset is empty."
assert any(any(token_id != tokenizer.pad_token_id for token_id in row) for row in train_tok["labels"]), "Training labels contain only padding."

data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer, model=model, label_pad_token_id=-100, pad_to_multiple_of=8 if torch.cuda.is_available() else None
)

# Check one forward pass before committing to all 15 epochs.
model.config.use_cache = False
model.train()
probe = data_collator([train_tok[i] for i in range(min(2, len(train_tok)))])
probe = {k: v.to(DEVICE) for k, v in probe.items()}
model = model.to(DEVICE)
with torch.no_grad():
    probe_loss = model(**probe).loss
if not torch.isfinite(probe_loss).item() or probe_loss.item() <= 0:
    raise RuntimeError(f"Invalid initial loss ({probe_loss.item()}). Stop here; do not run training until the dataset/model issue is fixed.")
print(f"Initial sanity-check loss: {probe_loss.item():.6f}")

training_args = Seq2SeqTrainingArguments(
    output_dir=TRAIN_OUTPUT_DIR,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-4,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=8,
    weight_decay=0.01,
    num_train_epochs=15,
    warmup_ratio=0.05,
    lr_scheduler_type="linear",
    predict_with_generate=False,
    fp16=False,
    bf16=False,
    logging_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    save_total_limit=2,
    report_to="none",
    seed=SEED,
    dataloader_pin_memory=torch.cuda.is_available(),
    optim="adamw_torch"
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_tok,
    eval_dataset=val_tok,
    tokenizer=tokenizer,
    data_collator=data_collator
)

train_result = trainer.train()
trainer.save_model(TRAIN_OUTPUT_DIR)
tokenizer.save_pretrained(TRAIN_OUTPUT_DIR)

# Export adapter only after successful finite-loss training.
final_metrics = trainer.evaluate()
if not np.isfinite(final_metrics.get("eval_loss", np.nan)):
    raise RuntimeError("Validation loss is NaN/Inf. Adapter export is stopped; do not use this model for the website.")
if not np.isfinite(train_result.training_loss) or train_result.training_loss <= 0:
    raise RuntimeError(f"Training loss is invalid ({train_result.training_loss}). Adapter export is stopped.")

os.makedirs(ADAPTER_DIR, exist_ok=True)
trainer.model.save_pretrained(ADAPTER_DIR)
tokenizer.save_pretrained(ADAPTER_DIR)
print(f"Training completed. Training loss: {train_result.training_loss:.6f}")
print(f"Final validation loss: {final_metrics['eval_loss']:.6f}")
print("Adapter folder:", ADAPTER_DIR)
print("Adapter files:", os.listdir(ADAPTER_DIR))

