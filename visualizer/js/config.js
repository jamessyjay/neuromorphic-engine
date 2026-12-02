import * as THREE from 'three';

export const FLAG_IS_INHIBITED = 1;
export const FLAG_IS_PREDICTIVE = 2;

export const TYPE_COLORS = {
    0: new THREE.Color(0x00aaff), 1: new THREE.Color(0x44ff44),
    2: new THREE.Color(0xffaa00), 3: new THREE.Color(0xff00ff),
    4: new THREE.Color(0xff4444), 5: new THREE.Color(0xff0044), // Photoreceptor (Bright Neon Red)
    6: new THREE.Color(0x00ffff), 
    dead_calcium: new THREE.Color(0xff2222), // Red for calcium overload
    dead_atp: new THREE.Color(0x2222ff),     // Blue for hypoxia/starvation
    dead_regen: new THREE.Color(0x22ff22),   // Green for regenerating (Phoenix)
    dead: new THREE.Color(0x220000)
};

export const LAYER_COLORS = {
    6: new THREE.Color(0x000080),
    5: new THREE.Color(0xff0000),
    4: new THREE.Color(0xffff00),
    2: new THREE.Color(0x00ffff),
    1: new THREE.Color(0xffffff),
    0: new THREE.Color(0x44ff44)
};

export const LAYER_NAMES = {
    6: "L6 - LOCATION",
    5: "L5 - OUTPUT",
    4: "L4 - INPUT",
    2: "L2/3 - FEATURE",
    1: "L1 - FEEDBACK",
    0: "L0 - RETINA"
};

export const MAX_PULSES = 3000;
export const PULSE_SPEED = 0.015;
export const VISUAL_SAMPLING = 0.3;
