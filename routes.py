import asyncio
import base64
import io
import logging
import os
from fastapi import APIRouter, HTTPException, Depends
import numpy as np
from pydantic import BaseModel
from utils import build_sound, calculate_wpm_from_audio, classify_expression, classify_intensity, classify_rate, classify_smoothness, classify_tempo, denoise_audio_bytes, extract_intensity_praat, get_audio_duration, get_error_arrays, get_pause_count, split_into_phonemes, processLP, extract_pitch_praat, classify_pitch, calculate_reading_complexity, get_score, to_ipa, wpm_from_duration
from schemas import TextData, audioData, PhonemesRequest, PhonemesResponse, ErrorArraysResponse, AudioProcessingResponse, ReadingComplexityRequest, ReadingComplexityResponse
from typing import List
import jiwer
from starlette.concurrency import run_in_threadpool

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

router = APIRouter()

# The handlers below do blocking work (ffmpeg, parselmouth, jiwer). As
# `async def` that work ran on the event loop, so one request froze the whole
# worker: other requests and /ping waited behind it. They are plain `def` now
# (FastAPI runs them in its thread pool), except /audio_processing, see below.

# /audio_processing is the heavy call (denoise + pause detection + pitch).
# Each worker runs at most this many at once; the rest wait here without
# holding a thread. Without a cap, every request runs at the same time, they
# all slow down together, and the follow-up /getTextMatrices calls miss
# learner-ai's 5 s timeout. Workers = CPUs, so the cap is per CPU.
AUDIO_PROCESSING_CONCURRENCY = max(1, int(os.getenv("AUDIO_PROCESSING_CONCURRENCY", "2")))
_audio_slots = asyncio.Semaphore(AUDIO_PROCESSING_CONCURRENCY)

@router.post('/getTextMatrices', response_model=ErrorArraysResponse, summary="Compute Text Matrices", description="Computes WER, CER, insertion, deletion, substitution, confidence char list, missing char list, construct text", responses={
    400: {
        "description": "Bad Request",
        "content": {
            "application/json": {
                "example": {"detail": "Reference text must be provided."}
            }
        }
    },
    422: {
        "description": "Unprocessable Entity",
        "content": {
            "application/json": {
                "example": {
                    "detail": [
                        {
                            "loc": ["body", "text"],
                            "msg": "field required",
                            "type": "value_error.missing"
                        }
                    ]
                }
            }
        }
    },
    500: {
        "description": "Internal Server Error",
        "content": {
            "application/json": {
                "example": {"detail": "Unexpected error: Error processing characters: <error_message>"}
            }
        }
    }
})
def compute_errors(data: TextData):
    try:
        # Validate input data
        if not data.reference:
            raise HTTPException(status_code=400, detail="Reference text must be provided.")

        reference = data.reference
        hypothesis = data.hypothesis if data.hypothesis is not None else ""
        language = data.language


        # Validate language
        allowed_languages = {"en", "ta", "te", "kn", "hi", "gu", "or", "ne"}

        if language not in allowed_languages:
            raise HTTPException(status_code=400, detail=f"Unsupported language: {language}. Supported languages are: {', '.join(allowed_languages)}")

        # Process character-level differences
        try:
            charOut = jiwer.process_characters(reference, hypothesis)
        except Exception as e:
            logger.error(f"Error processing characters: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Error processing characters: {str(e)}")

        # Compute WER
        try:
            wer = jiwer.wer(reference, hypothesis)
        except Exception as e:
            logger.error(f"Error computing WER: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Error computing WER: {str(e)}")

        confidence_char_list = []
        missing_char_list = []
        construct_text = ""

        if language == "en":
            try:
                confidence_char_list, missing_char_list, construct_text = processLP(reference, hypothesis)
            except Exception as e:
                logger.error(f"Error processing LP: {str(e)}")
                raise HTTPException(status_code=500, detail=f"Error processing LP: {str(e)}")

        # Extract error arrays
        try:
            error_arrays = get_error_arrays(charOut.alignments, reference, hypothesis)
        except Exception as e:
            logger.error(f"Error extracting error arrays: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Error extracting error arrays: {str(e)}")
        
        tempo_wpm = 0.0
        tempo_class = None
        rate_class = None
        pause_count = None
        # The caller can send the duration and pause count that /audio_processing
        # already returned for this audio instead of the audio itself: the
        # values are the same, and the audio is not decoded or run through
        # pause detection (an ffmpeg process) a second time.
        audio_meta_sent = data.audio_duration_sec is not None and data.pause_count is not None
        if (data.base64_string or audio_meta_sent) and hypothesis.strip():
            if audio_meta_sent:
                tempo_wpm = wpm_from_duration(hypothesis, data.audio_duration_sec)
                pause_count = data.pause_count
            else:
                # Use your new utility function
                tempo_wpm = calculate_wpm_from_audio(hypothesis, data.base64_string)
                try:
                    audio_bytes = base64.b64decode(data.base64_string)
                    audio_io = io.BytesIO(audio_bytes)
                    p_count, avg_pause  = get_pause_count(audio_io)
                    pause_count = p_count
                except Exception as e:
                    logger.error(f"Error processing pause count: {str(e)}")
                    pause_count = None

            # Determine if reference is a single word
            single_word = len(reference.split()) == 1
            # Classify tempo using both wpm and pause_count
            tempo_class = classify_tempo(tempo_wpm, pause_count, language, single_word)
            rate_class = classify_rate(tempo_wpm, language, single_word)

        return {
            "wer": wer,
            "cer": charOut.cer,
            "insertion": error_arrays['insertion'],
            "insertion_count": len(error_arrays['insertion']),
            "deletion": error_arrays['deletion'],
            "deletion_count": len(error_arrays['deletion']),
            "substitution": error_arrays['substitution'],
            "substitution_count": len(error_arrays['substitution']),
            "confidence_char_list": confidence_char_list,
            "missing_char_list": missing_char_list,
            "construct_text": construct_text,
            "tempo_classification": tempo_class,
            "words_per_minute": tempo_wpm,
            "rate_classification": rate_class,
            "pause_count": pause_count
        }
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")
    
@router.post("/getPhonemes", response_model=PhonemesResponse, summary="Get Phonemes", description="Converts text into phonemes.", responses={
    400: {
        "description": "Bad Request",
        "content": {
            "application/json": {
                "example": {"detail": "Input text cannot be empty."}
            }
        }
    },
    422: {
        "description": "Unprocessable Entity",
        "content": {
            "application/json": {
                "example": {
                    "detail": [
                        {
                            "loc": ["body", "text"],
                            "msg": "field required",
                            "type": "value_error.missing"
                        }
                    ]
                }
            }
        }
    },
    500: {
        "description": "Internal Server Error",
        "content": {
            "application/json": {
                "example": {"detail": "Unexpected error: Error getting phonemes: <error_message>"}
            }
        }
    }
})
def get_phonemes(data: PhonemesRequest):
    try:
        if not data.text.strip():
            raise HTTPException(status_code=400, detail="Input text cannot be empty.")

        phonemesList = split_into_phonemes(to_ipa(data.text))
        return {"phonemes": phonemesList}
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"Error getting phonemes: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error getting phonemes: {str(e)}")
    
@router.post('/audio_processing', response_model=AudioProcessingResponse, summary="Process Audio", description="Processes audio by denoising and detecting pauses.", responses={
    400: {
        "description": "Bad Request",
        "content": {
            "application/json": {
                "example": {"detail": "Base64 string of audio must be provided."}
            }
        }
    },
    422: {
        "description": "Unprocessable Entity",
        "content": {
            "application/json": {
                "example": {
                    "detail": [
                        {
                            "loc": ["body", "text"],
                            "msg": "field required",
                            "type": "value_error.missing"
                        }
                    ]
                }
            }
        }
    },
    500: {
        "description": "Internal Server Error",
        "content": {
            "application/json": {
                "example": {"detail": "Unexpected error: <error_message>"}
            }
        }
    }
})
async def audio_processing(data: audioData):
    async with _audio_slots:
        return await run_in_threadpool(_audio_processing, data)


def _audio_processing(data: audioData):
    try:
        # Validate input data
        if not data.base64_string:
            raise HTTPException(status_code=400, detail="Base64 string of audio must be provided.")
        if not data.contentType:
            raise HTTPException(status_code=400, detail="Content type must be specified.")
        
        try:
            audio_data = data.base64_string
            audio_bytes = base64.b64decode(audio_data)
            audio_io = io.BytesIO(audio_bytes)
        except Exception as e:
            logger.error(f"Invalid base64 string: {str(e)}")
            raise HTTPException(status_code=400, detail=f"Invalid base64 string: {str(e)}")

        audio_duration_sec = None
        try:
            audio_duration_sec = get_audio_duration(audio_bytes)
        except Exception as e:
            logger.error(f"Error reading audio duration: {str(e)}")

        pause_count = None
        avg_pause = None
        denoised_audio_base64 = ""
        pitch_classification = None
        pitch_mean = None
        pitch_std = None
        intensity_classification = None
        intensity_mean = None
        intensity_std = None
        expression_classification = None
        smoothness_classification = None

        if data.enablePauseCount:
            try:
                p_count, avg_pause = get_pause_count(audio_io)
                pause_count = p_count
                smoothness_classification = classify_smoothness(p_count, avg_pause)
                if pause_count is None:
                    logger.error("Error during pause count detection")
                    raise HTTPException(status_code=500, detail="Error during pause count detection")
            except Exception as e:
                logger.error(f"Error during pause count detection: {str(e)}")
                raise HTTPException(status_code=500, detail=f"Error during pause count detection: {str(e)}")
            # IMPORTANT: Re-seek audio_io if used again, or re-decode audio because we've consumed it
            audio_io.seek(0)

        # Audio used for prosody: denoised when enabled, else the original.
        processed_bytes = audio_bytes
        if data.enableDenoiser:
            try:
                processed_bytes = denoise_audio_bytes(audio_bytes, data.contentType)
                if processed_bytes is None:
                    logger.error("Error during audio denoising")
                    raise HTTPException(status_code=500, detail="Error during audio denoising")
            except ValueError as e:
                logger.error(f"Value error in denoise_with_rnnoise: {str(e)}")
                raise HTTPException(status_code=400, detail=f"Value error in denoise_with_rnnoise: {str(e)}")
            except RuntimeError as e:
                logger.error(f"Runtime error in denoise_with_rnnoise: {str(e)}")
                raise HTTPException(status_code=500, detail=f"Runtime error in denoise_with_rnnoise: {str(e)}")
            except Exception as e:
                logger.error(f"Unexpected error in denoise_with_rnnoise: {str(e)}")
                raise HTTPException(status_code=500, detail=f"Unexpected error in denoise_with_rnnoise: {str(e)}")

        # Sending the processed audio back is optional: learner-ai does not use
        # it and sends return_audio=false. Default (true) keeps the old response.
        if data.return_audio:
            if data.enableDenoiser:
                denoised_audio_base64 = base64.b64encode(processed_bytes).decode('utf-8')
            else:
                # If denoiser is not enabled, just keep original audio
                denoised_audio_base64 = audio_data

        if data.enable_prosody_fluency:
            try:
                # Parse the WAV once for both pitch and intensity.
                sound = build_sound(processed_bytes)

                # If we need pitch (or expression requires pitch)
                pitch_values = extract_pitch_praat(sound)
                if pitch_values.size > 0:
                    pitch_classification = classify_pitch(pitch_values)
                    pitch_mean = float(np.round(np.mean(pitch_values), 2))
                    pitch_std = float(np.round(np.std(pitch_values), 2))
                else:
                    pitch_classification = "N/A"

                # If we need intensity (or expression requires intensity)
                intensity_values = extract_intensity_praat(sound, intensity_threshold=30)
                if intensity_values.size > 0:
                    intensity_classification = classify_intensity(intensity_values)
                    intensity_mean = float(np.round(np.mean(intensity_values), 2))
                    intensity_std = float(np.round(np.std(intensity_values), 2))
                else:
                    intensity_classification = "N/A"
                # If expression is requested, we need both pitch & intensity
                expression_classification = classify_expression(pitch_values, intensity_values)
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Error computing prosody and fluency: {str(e)}")

        return {
            "denoised_audio_base64": denoised_audio_base64,
            "pause_count": pause_count,
            "avg_pause": avg_pause,
            "smoothness_classification": smoothness_classification,
            "pitch_classification": pitch_classification,
            "pitch_mean": pitch_mean,
            "pitch_std": pitch_std,
            "intensity_classification": intensity_classification,
            "intensity_mean": intensity_mean,
            "intensity_std": intensity_std,
            "expression_classification": expression_classification,
            "audio_duration_sec": audio_duration_sec,
        }
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")

@router.post('/getReadingComplexity', response_model=ReadingComplexityResponse, summary="Calculate Reading Complexity", description="Calculates reading complexity score for text in supported languages.", responses={
    400: {
        "description": "Bad Request",
        "content": {
            "application/json": {
                "example": {"detail": "Text cannot be empty."}
            }
        }
    },
    422: {
        "description": "Unprocessable Entity",
        "content": {
            "application/json": {
                "example": {
                    "detail": [
                        {
                            "loc": ["body", "text"],
                            "msg": "field required",
                            "type": "value_error.missing"
                        }
                    ]
                }
            }
        }
    },
    500: {
        "description": "Internal Server Error",
        "content": {
            "application/json": {
                "example": {"detail": "Unexpected error: <error_message>"}
            }
        }
    }
})
def get_reading_complexity(data: ReadingComplexityRequest):
    try:
        # Validate input data
        if not data.text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty.")
        
        # Validate language
        allowed_languages = {"kn", "te", "hi", "ne"}
        if data.language not in allowed_languages:
            raise HTTPException(status_code=400, detail=f"Unsupported language: {data.language}. Supported languages are: {', '.join(allowed_languages)}")

        # Calculate reading complexity
        try:
            total_score, scores_data, syllable_count = calculate_reading_complexity(data.text, data.language)
        except Exception as e:
            logger.error(f"Error calculating reading complexity: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Error calculating reading complexity: {str(e)}")

        return {
            "total_score": total_score
        }
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")
