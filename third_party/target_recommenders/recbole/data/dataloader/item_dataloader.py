"""
recbole.data.dataloader.item_dataloader
################################################
"""
import torch

from recbole.data.dataloader.abstract_dataloader import AbstractDataLoader
from recbole.data.interaction import Interaction


class ItemDataLoader(AbstractDataLoader):
    """:class:`ItemDataLoader` will return a batch of data which only contains item-id when it is iterated.

    Args:
        config (Config): The config of dataloader.
        dataset (Dataset): The dataset of dataloader.
        sampler (Sampler): The sampler of dataloader.
        shuffle (bool, optional): Whether the dataloader will be shuffle after a round. Defaults to ``False``.

    Attributes:
        shuffle (bool): Whether the dataloader will be shuffle after a round.
            However, in :class:`UserDataLoader`, it's guaranteed to be ``True``.
    """

    def __init__(self, config, dataset, sampler, shuffle=False):
        if shuffle is False:
            shuffle = True
            self.logger.warning('UserDataLoader must shuffle the data.')

        self.iid_field = dataset.iid_field
        self.item_list = Interaction({self.iid_field: torch.arange(dataset.item_num)})

        super().__init__(config, dataset, sampler, shuffle=shuffle)

    def _init_batch_size_and_step(self):
        batch_size = self.config['train_batch_size']
        self.step = batch_size
        self.set_batch_size(batch_size)

    @property
    def pr_end(self):
        return len(self.item_list)

    def _shuffle(self):
        self.item_list.shuffle()

    def _next_batch_data(self):
        cur_data = self.item_list[self.pr:self.pr + self.step]
        self.pr += self.step
        return cur_data
