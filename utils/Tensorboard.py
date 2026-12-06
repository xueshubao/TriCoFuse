from torch.utils.tensorboard import SummaryWriter

writer = None

def init_writer(log_dir):
    global writer
    writer = SummaryWriter(log_dir)
    return writer

def close_writer():
    global writer
    if writer is not None:
        writer.close()
