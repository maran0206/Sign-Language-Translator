"""Entry point for the ISL Translator web server"""

import uvicorn
from src.video_processing.video_capture import VideoCaptureModule
from src.video_processing.landmark_extractor import LandmarkExtractorModule
from src.services.sequence_model import SequenceModel
from src.output.translation_output import TranslationOutputModule
from src.utils.offline_processor import OfflineProcessor
from src.web.api_server import create_app

app = create_app(
    video_capture=VideoCaptureModule(camera_id=0),
    landmark_extractor=LandmarkExtractorModule(),
    sequence_model=SequenceModel(
        vocab_size=9,
        model_path="models/isl_model.weights.h5",
        vocab_path="models/isl_model_vocab.json",
    ),
    output_handler=TranslationOutputModule(),
    offline_processor=OfflineProcessor(),
)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
