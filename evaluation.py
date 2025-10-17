import torch
import torch.nn.functional as F


def calc_loss_batch(inputs, targets, model, device):
    inputs = inputs.to(device)
    targets = targets.to(device)
    
    output = model(inputs)
    last_token_logits = output[:, -1, :]
    
    loss = F.cross_entropy(last_token_logits, targets)
    return loss


def calc_loss_loader(loader, model, device, num_batches=None):
    if len(loader) == 0:
        return float("nan")
    
    batches_to_process = num_batches if num_batches is not None else len(loader)
    batches_to_process = min(batches_to_process, len(loader))
    
    accumulated_loss = 0.0
    
    for batch_idx, (inputs, targets) in enumerate(loader):
        if batch_idx >= batches_to_process:
            break
            
        batch_loss = calc_loss_batch(inputs, targets, model, device)
        accumulated_loss += batch_loss.item()
    
    average_loss = accumulated_loss / batches_to_process
    return average_loss


def calc_accuracy_loader(loader, model, device, num_batches=None):
    model.eval()
    
    total_correct = 0
    total_samples = 0

    batches_to_process = num_batches if num_batches is not None else len(loader)
    batches_to_process = min(batches_to_process, len(loader))
    
    for batch_idx, (inputs, targets) in enumerate(loader):
        if batch_idx >= batches_to_process:
            break
            
        inputs = inputs.to(device)
        targets = targets.to(device)

        with torch.no_grad():
            output = model(inputs)
            last_logits = output[:, -1, :]
            
        predictions = torch.argmax(last_logits, dim=-1)

        total_samples += predictions.shape[0]
        total_correct += (predictions == targets).sum().item()
    
    accuracy = total_correct / total_samples
    return accuracy


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    
    with torch.no_grad():
        training_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        validation_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    
    model.train()
    
    return training_loss, validation_loss

