#!/usr/bin/env python
"""Run initial training for all PLCs."""
from scheduler.jobs import train_all_plcs
import logging
from utils.logger import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

if __name__ == "__main__":
    logger.info("Starting initial training")
    train_all_plcs()
    logger.info("Training complete")