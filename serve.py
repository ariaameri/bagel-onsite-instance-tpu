import logging

import uvicorn

from common.logging import setup_logging

if __name__ == "__main__":
    setup_logging()
    logging.getLogger(__name__).info("starting TPU instance server")
    uvicorn.run("api.app:app", host="0.0.0.0", port=8002, reload=False)
