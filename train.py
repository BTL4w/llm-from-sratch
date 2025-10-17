import torch
from evaluation import calc_loss_batch, evaluate_model, calc_accuracy_loader


def train_classifier_simple(model, train_loader, val_loader, optimizer, device, 
                           num_epochs, eval_freq, eval_iter):
    train_loss_history = []
    val_loss_history = []
    train_acc_history = []
    val_acc_history = []
    
    total_examples = 0
    step_count = -1

    for epoch in range(num_epochs):
        model.train()

        for inputs, targets in train_loader:
            optimizer.zero_grad()
            
            batch_loss = calc_loss_batch(inputs, targets, model, device)
            batch_loss.backward()
            optimizer.step()
            
            batch_size = inputs.shape[0]
            total_examples += batch_size
            step_count += 1

            if step_count % eval_freq == 0:
                t_loss, v_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_loss_history.append(t_loss)
                val_loss_history.append(v_loss)
                
                epoch_num = epoch + 1
                print(f"Ep {epoch_num} (Step {step_count:06d}): "
                      f"Train loss {t_loss:.3f}, Val loss {v_loss:.3f}")

        train_acc = calc_accuracy_loader(train_loader, model, device, num_batches=eval_iter)
        val_acc = calc_accuracy_loader(val_loader, model, device, num_batches=eval_iter)
        
        print(f"Training accuracy: {train_acc*100:.2f}% | "
              f"Validation accuracy: {val_acc*100:.2f}%")
        
        train_acc_history.append(train_acc)
        val_acc_history.append(val_acc)

    return train_loss_history, val_loss_history, train_acc_history, val_acc_history, total_examples

