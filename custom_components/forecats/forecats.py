"""Generate pet pictures based on weather forecasts using Gemini."""

import io
import logging
import random
import textwrap
from datetime import datetime
from pathlib import Path

from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

try:
    from .image_processing import recolor_image, resize_image
    from .models import GenerateRequest
except ImportError:  # For local testing
    from image_processing import recolor_image, resize_image
    from models import GenerateRequest

_LOGGER = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}


class ActivityPlan(BaseModel):
    """Structured output for activity and localized weather label."""

    activity: str = Field(description="Short (<5 words) description of the activity in English")
    foreground: str = Field(
        description="What the pets are doing, including clothing/accessories, in English"
    )
    background: str = Field(
        description="Background elements like buildings, trees, furniture, in English"
    )
    weather_label: str = Field(
        description="Max 3 words describing the weather conditions, strictly translated into the requested target language"
    )


def generate_pet_pic(data: GenerateRequest, config_dir: str) -> tuple[Path, Path]:
    """Generate, crop, and dither a pet picture based on the current weather using gemini.

    Args:
        data: Pydantic model containing all generation parameters
        config_dir: Home Assistant configuration directory for saving data

    Returns:
        tuple[Path, Path]: Filepaths of the saved PNG images (original and recolored).

    """
    # Setup paths relative to HA config directory
    config_path = Path(config_dir)
    data_dir = config_path / "forecats_data"

    if data.output_dir:
        out_path = Path(data.output_dir)
        static_dir = out_path if out_path.is_absolute() else config_path / out_path
    else:
        static_dir = config_path / "www" / "daily_forecats"

    data_dir.mkdir(parents=True, exist_ok=True)
    static_dir.mkdir(parents=True, exist_ok=True)

    prompt_history_filepath = data_dir / "forecats_prompt_history.txt"

    # Load resources
    prompt_history = load_prompt_history(prompt_history_filepath)
    images = {}
    if data.input_image_dir:
        images.update(load_images_from_dir(data.input_image_dir))
    if data.input_image_paths:
        images.update(load_images(data.input_image_paths))
    if not images:
        _LOGGER.warning("No images loaded — generation may produce generic results.")

    art_style = random.choice(data.art_styles)
    _LOGGER.info(f"Selected art style: {art_style}")

    # Generate activity description & localized weather label
    client = genai.Client(api_key=data.gemini_api_key)
    activity, weather_label = generate_activity(client, data, prompt_history)

    _LOGGER.info(f"Generated activity: {activity}")
    _LOGGER.info(f"Localized weather label ({data.language}): {weather_label}")

    # Update prompt history
    prompt_history.append(activity)
    prompt_history = prompt_history[-20:]
    save_prompt_history(prompt_history_filepath, prompt_history)

    # Generate image
    _LOGGER.info(f"Generating image for: {activity}")
    image = generate_image(client, data, activity, weather_label, images, art_style)

    # Post-process image
    resized_image = resize_image(image.copy(), data.final_image_size)
    optimized_image = recolor_image(resized_image, data.display_profile)

    # Save current images
    base_name = Path(data.output_filename).stem if data.output_filename else "forecats"
    original_filepath = static_dir / f"{base_name}_original.png"
    optimized_filepath = static_dir / f"{base_name}_optimized.png"
    image.save(original_filepath)
    optimized_image.save(optimized_filepath)

    _LOGGER.info(
        f"Images saved to {static_dir} as {base_name}_original.png and {base_name}_optimized.png"
    )

    # Save daily archive copy if archive_dir is configured
    if data.archive_dir:
        arch_path = Path(data.archive_dir)
        archive_folder = arch_path if arch_path.is_absolute() else config_path / arch_path
        archive_folder.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        archive_opt_path = archive_folder / f"{base_name}_{timestamp}.png"
        optimized_image.save(archive_opt_path)
        _LOGGER.info(f"Archived optimized image to {archive_opt_path}")

        if data.archive_original:
            archive_orig_path = archive_folder / f"{base_name}_{timestamp}_original.png"
            image.save(archive_orig_path)
            _LOGGER.info(f"Archived original image to {archive_orig_path}")

    return original_filepath, optimized_filepath


def load_prompt_history(filepath: Path) -> list[str]:
    """Load past prompts from file."""
    if filepath.exists():
        return [line for line in filepath.read_text().splitlines() if line.strip()]
    filepath.parent.mkdir(parents=True, exist_ok=True)
    return []


def save_prompt_history(filepath: Path, history: list[str]) -> None:
    """Save prompt history to file."""
    Path(filepath).write_text("\n".join(history))


def _resize_image(img_path: Path, max_size: int = 1024) -> Image.Image:
    with Image.open(img_path) as img:
        img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        return img.copy()


def load_images(image_paths: list[str], max_size: int = 1024) -> dict[str, Image.Image]:
    """Load and resize images."""
    paths = [Path(p) for p in image_paths]
    valid_paths = [p for p in paths if p.exists()]
    if not valid_paths:
        _LOGGER.warning(f"No valid image paths found from: {paths}")
    return {p.name: _resize_image(p, max_size) for p in valid_paths}


def load_images_from_dir(dir_path: str, max_size: int = 1024) -> dict[str, Image.Image]:
    """Load and resize all images from a directory."""
    path = Path(dir_path)
    if not path.is_dir():
        _LOGGER.warning(f"input_image_dir not found: {path}")
        return {}
    files = [p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
    if not files:
        _LOGGER.warning(f"No image files found in: {path}")
    return {p.name: _resize_image(p, max_size) for p in files}


def generate_activity(
    client: genai.Client,
    data: GenerateRequest,
    prompt_history: list[str],
) -> tuple[str, str]:
    """Describe an activity for the pets and generate a localized weather label."""
    pet_types = ", ".join(f"{pet.name}, {pet.type}" for pet in data.pets)
    activity_prompt = textwrap.dedent(
        f"""
        You are a prompt generator for a static AI cartoon art generation model. Your task is to:
        1. Generate a seasonally appropriate activity in English for {len(data.pets)} pets to do together based on the date and weather conditions provided.
        2. Generate a short weather description (strictly 1 to 3 words) written in {data.language}.

        The pets are: {pet_types}.

        The date is {data.forecast.get("datetime", "")}.

        The weather forecast is for {data.location}.

        The forecast is:
        {data.forecast}

        The last 20 activities you generated were:
        {prompt_history}

        ************************************************

        Heuristics for the activity (in English):
        - You can anthropomorphize the pets to do human-like activities, or you can make them do more pet-like activities occasionally.
        - The activity can be either indoors or outdoors and must be seasonally appropriate.
        - Activities should be 30% set in locations in {data.location}, 20% set in other specific locations with similar weather, and 50% set in generic locations.
        - The mix of indoor/outdoor should be seasonally appropriate. Summer is mostly outdoor, winter is 50/50 indoor/outdoor.
        - It can be a mundane activity (waiting for the bus, commuting, shopping, reading, etc.) or it can be exciting (playing in the snow, sports, going to a festival, playing tag, games, etc.).
        - Do not describe the general appearance of the pets, with the exception of clothing or accessories needed for the activity.
        - The activity should involve all {len(data.pets)} pets.
        - The activity must not be similar to any of the last 20 activities you generated.

        Rules for weather_label:
        - Must be written strictly in {data.language}.
        - Must be 1 to 3 words maximum (e.g., for Italian: "Soleggiato", "Pioggia leggera", "Parzialmente nuvoloso").
        """,
    )

    activity_response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=activity_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ActivityPlan,
        ),
    )

    if not activity_response.text:
        msg = "Gemini returned no activity."
        raise RuntimeError(msg)

    plan = ActivityPlan.model_validate_json(activity_response.text)
    activity_str = (
        f"Activity: {plan.activity}, Foreground: {plan.foreground}, Background: {plan.background}"
    )
    return activity_str, plan.weather_label


def generate_image(
    client: genai.Client,
    data: GenerateRequest,
    activity: str,
    weather_label: str,
    input_images: dict[str, Image.Image],
    art_style: str,
) -> Image.Image:
    """Generate a cartoon image of pets based on the weather forecast and activity using gemini."""
    pets_information = "\n".join(
        f"- {pet.name}, {pet.type}, {pet.description}" for pet in data.pets
    )

    high_temp = data.forecast.get("temperature", "")
    low_temp = data.forecast.get("templow", "")
    if low_temp != "" and low_temp is not None:
        temp_range_text = f"{high_temp}{data.temperature_unit} / {low_temp}{data.temperature_unit}"
    else:
        temp_range_text = f"{high_temp}{data.temperature_unit}"

    image_generation_prompt = textwrap.dedent(
        f"""
        You are an AI artist creating daily weather illustrations featuring pets based on a weather forecast and an activity that will be given to you. Your task is to generate a vibrant and engaging illustration that captures the essence of the weather conditions and the pets' activity in a specific art style.

        The weather conditions in {data.location} on {data.forecast.get("datetime", "")} are:
        {data.forecast}

        You have {len(data.pets)} pets to illustrate, here are their name, type, and descriptions:
        {pets_information}

        The activity they are doing today is:
        {activity}

        The art style should be:
        {art_style}

        You will be given {len(input_images)} input images with these names (in this order):
        {", ".join(input_images.keys())}

        ***********************************************

        Create a vibrant and engaging illustration in the recommended style that captures the essence of the weather conditions and the pets' activity. Use colors and elements that reflect the forecasted weather, making the scene lively and appropriate for the time of year.

        Additionally, create a small box in the bottom left corner.
        The text inside this box MUST be written in {data.language} and display ONLY the following two exact lines of text:
        Line 1: "{weather_label}"
        Line 2: "{temp_range_text}"

        Heuristics:
        - Try to capture the mood of the weather, season, and activity in the illustration (e.g., bright and sunny, cozy indoors during snow, etc.).
        - Try to capture the pets personalities, but it is okay if they change based on the weather and activity.
        - This is for a color e-ink screen. I will handle the dithering later, but try to avoid very fine details that may be lost in dithering.

        Rules:
        - Only generate a single image.
        - The final image will be cropped in postprocessing to {data.final_image_size}, so compose the image accordingly and DON'T place anything near the edges.
        - The weather is important, so include elements that clearly indicate the weather conditions.
        - Do not place the temperature box too close to the edge, or overlapping any important details.
        - CRITICAL TEXT BOX RULES:
          - Render the exact characters provided inside the quotation marks for Line 1 and Line 2.
          - Do NOT translate, alter, or add any extra words (such as "High", "Low", "Max", "Min").
          - Style the box with a solid pure white background, a crisp black border, and bold solid black text so it stays sharp and readable after e-ink dithering.
        - Use the input images as references for the pets' appearances.
        - Style the pets to fit the activity and weather conditions.
        """,
    )

    response = client.models.generate_content(
        model="gemini-3-pro-image-preview",
        contents=[image_generation_prompt, *input_images.values()],
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=types.ImageConfig(
                aspect_ratio=data.image_gen_aspect_ratio,
                image_size=data.image_gen_resolution,
            ),
        ),
    )

    if not response.parts:
        msg = "Gemini returned no image."
        raise RuntimeError(msg)

    for part in response.parts:
        img = part.as_image()
        if img and img.image_bytes:
            with Image.open(io.BytesIO(img.image_bytes)) as img_pil:
                return img_pil.copy()

    msg = "No image part in response."
    raise RuntimeError(msg)
