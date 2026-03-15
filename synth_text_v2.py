"""
Synthetic radiology report generation for multi-label tumor characterization.
Generates realistic reports based on all 7 tumor attributes.
"""

import os
import json
import random
import numpy as np
from typing import Dict, List
import argparse
from tqdm import tqdm


# Report templates with variants
TEMPLATES = [
    {
        "findings": "Axial T1 post-contrast images reveal a {size_phrase} {enhancement_phrase} intra-axial mass in the {location} measuring approximately {max_d_cm} cm with surrounding FLAIR hyperintensity consistent with {edema_phrase}. Estimated tumor volume is {size_cc:.2f} cc. The lesion demonstrates {shape_phrase} margins.",
        "impression": "1) {enhancement_phrase2} {location} mass, ~{max_d_cm} cm, suspicious for high-grade glioma. 2) Associated {edema_phrase}. {mass_effect_phrase}"
    },
    {
        "findings": "There is an intra-axial lesion centered in the {location} with {enhancement_phrase} on T1CE. Lesion maximal diameter ~{max_d_cm} cm and volume ~{size_cc:.2f} cc. Adjacent FLAIR shows {edema_phrase}. The mass exhibits {shape_phrase} borders.",
        "impression": "{enhancement_phrase2} intra-axial tumor, likely aggressive. {mass_effect_phrase}"
    },
    {
        "findings": "MRI demonstrates a {size_phrase} enhancing lesion in the {location} hemisphere. The mass measures {max_d_cm} cm in maximum dimension with an estimated volume of {size_cc:.2f} cc. {edema_phrase2} is present in the peritumoral region. {shape_description}",
        "impression": "Enhancing {location} mass consistent with glioma. {mass_effect_phrase}"
    },
    {
        "findings": "Intra-axial {size_phrase} mass identified in the {location}. Post-contrast images show {enhancement_phrase}. Tumor volume estimated at {size_cc:.2f} cc with maximum diameter of {max_d_cm} cm. {edema_phrase2} surrounding the lesion. {shape_description}",
        "impression": "{enhancement_phrase2} {location} tumor. {mass_effect_phrase}"
    },
    {
        "findings": "Brain MRI reveals a {size_phrase} {enhancement_phrase} lesion in the {location} measuring {max_d_cm} cm (volume: {size_cc:.2f} cc). Peritumoral {edema_phrase} is noted. The lesion shows {shape_phrase} configuration.",
        "impression": "Intra-axial enhancing mass in {location}, suspicious for high-grade glioma. {mass_effect_phrase}"
    },
    {
        "findings": "A {size_phrase} intra-axial mass is present in the {location} with {enhancement_phrase} following contrast administration. The lesion measures approximately {max_d_cm} cm with an estimated volume of {size_cc:.2f} cc. {edema_phrase2} is present. {shape_description}",
        "impression": "Enhancing {location} mass, likely malignant glioma. {mass_effect_phrase}"
    }
]


def get_size_phrase(size_cat: str) -> str:
    """Get size description phrase."""
    phrases = {
        'Small': ['small', 'small-sized'],
        'Medium': ['moderately sized', 'medium-sized', 'intermediate-sized'],
        'Large': ['large', 'large-sized', 'extensive']
    }
    return random.choice(phrases.get(size_cat, ['moderately sized']))


def get_enhancement_phrase(enhancement: bool) -> tuple:
    """Get enhancement description phrases."""
    if enhancement:
        return (
            "heterogeneous enhancement",
            "heterogeneous enhancement",
            "Heterogeneous enhancement"
        )
    else:
        return (
            "minimal to no enhancement",
            "minimal enhancement",
            "Non-enhancing"
        )


def get_edema_phrase(edema_cat: str) -> tuple:
    """Get edema description phrases."""
    phrases = {
        'Mild': [
            ("mild surrounding edema", "Mild peritumoral edema"),
            ("mild peritumoral FLAIR hyperintensity", "Mild peritumoral edema"),
            ("minimal surrounding edema", "Mild peritumoral edema")
        ],
        'Moderate': [
            ("moderate surrounding edema", "Moderate peritumoral edema"),
            ("moderate peritumoral FLAIR hyperintensity", "Moderate peritumoral edema"),
            ("moderate vasogenic edema", "Moderate peritumoral edema")
        ],
        'Severe': [
            ("extensive surrounding edema", "Extensive peritumoral edema"),
            ("extensive peritumoral FLAIR hyperintensity", "Extensive peritumoral edema"),
            ("marked vasogenic edema", "Extensive peritumoral edema")
        ]
    }
    return random.choice(phrases.get(edema_cat, [("mild surrounding edema", "Mild peritumoral edema")]))


def get_shape_phrase(shape: str) -> str:
    """Get shape description phrase."""
    if shape == "irregular":
        phrases = [
            "irregular",
            "ill-defined",
            "infiltrative",
            "irregular and infiltrative"
        ]
    else:
        phrases = [
            "relatively well-defined",
            "regular",
            "well-circumscribed"
        ]
    return random.choice(phrases)


def get_shape_description(shape: str) -> str:
    """Get full shape description sentence."""
    if shape == "irregular":
        return "The lesion demonstrates irregular, infiltrative margins."
    else:
        return "The lesion shows relatively well-defined borders."


def get_mass_effect_phrase(mass_effect: bool) -> str:
    """Get mass effect description."""
    if mass_effect:
        phrases = [
            "Mass effect on adjacent structures is noted.",
            "There is associated mass effect with mild midline shift.",
            "Mass effect and mild midline shift are present.",
            "The lesion causes mass effect on surrounding structures."
        ]
        return random.choice(phrases)
    else:
        return "No significant mass effect."


def estimate_max_diameter_cm(size_cc: float) -> float:
    """Estimate maximum diameter from volume (assuming spherical approximation)."""
    # V = (4/3) * pi * r^3
    # r = (3V / (4*pi))^(1/3)
    # d = 2r
    if size_cc <= 0:
        return 0.0
    radius_cm = (3 * size_cc / (4 * np.pi)) ** (1/3)
    diameter_cm = 2 * radius_cm
    return diameter_cm


def generate_report(labels: Dict) -> Dict[str, str]:
    """
    Generate synthetic radiology report from labels.
    
    Args:
        labels: Dictionary with all tumor attributes
        
    Returns:
        Dictionary with 'findings' and 'impression' text
    """
    # Extract attributes
    size_cat = labels['size_cat']
    size_cc = labels['size_cc']
    enhancement = labels['enhancement']
    edema_cat = labels['edema_cat']
    location = labels['location']
    shape = labels['shape']
    mass_effect = labels['mass_effect']
    
    # Estimate diameter
    max_d_cm = estimate_max_diameter_cm(size_cc)
    
    # Get phrases
    size_phrase = get_size_phrase(size_cat)
    enh_phrase, enh_phrase2, enh_phrase3 = get_enhancement_phrase(enhancement)
    edema_phrase, edema_phrase2 = get_edema_phrase(edema_cat)
    shape_phrase = get_shape_phrase(shape)
    shape_description = get_shape_description(shape)
    mass_effect_phrase = get_mass_effect_phrase(mass_effect)
    
    # Select random template
    template = random.choice(TEMPLATES)
    
    # Fill template
    findings = template['findings'].format(
        size_phrase=size_phrase,
        enhancement_phrase=enh_phrase,
        enhancement_phrase2=enh_phrase3,
        location=location,
        max_d_cm=max_d_cm,
        size_cc=size_cc,
        edema_phrase=edema_phrase,
        edema_phrase2=edema_phrase2,
        shape_phrase=shape_phrase,
        shape_description=shape_description,
        mass_effect_phrase=mass_effect_phrase
    )
    
    impression = template['impression'].format(
        size_phrase=size_phrase,
        enhancement_phrase=enh_phrase,
        enhancement_phrase2=enh_phrase3,
        location=location,
        max_d_cm=max_d_cm,
        size_cc=size_cc,
        edema_phrase=edema_phrase,
        edema_phrase2=edema_phrase2,
        shape_phrase=shape_phrase,
        shape_description=shape_description,
        mass_effect_phrase=mass_effect_phrase
    )
    
    return {
        'findings': findings,
        'impression': impression,
        'full_text': f"FINDINGS: {findings}\n\nIMPRESSION: {impression}"
    }


def add_reports_to_labels(labels_file: str, output_file: str):
    """
    Add synthetic reports to existing labels JSONL file.
    
    Args:
        labels_file: Input JSONL file with labels
        output_file: Output JSONL file with labels + reports
    """
    entries = []
    
    # Read existing labels
    with open(labels_file, 'r') as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                entries.append(entry)
    
    print(f"Generating reports for {len(entries)} subjects...")
    
    # Generate reports
    for entry in tqdm(entries):
        labels = entry['labels']
        report = generate_report(labels)
        # Store report as string (full_text) for compatibility
        entry['report'] = report['full_text']
    
    # Save to output file
    with open(output_file, 'w') as f:
        for entry in entries:
            f.write(json.dumps(entry) + '\n')
    
    print(f"Reports generated and saved to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic radiology reports")
    parser.add_argument("--labels_file", type=str, required=True,
                       help="Input JSONL file with labels")
    parser.add_argument("--output_file", type=str, default="pairs.jsonl",
                       help="Output JSONL file with labels + reports")
    
    args = parser.parse_args()
    
    add_reports_to_labels(args.labels_file, args.output_file)

