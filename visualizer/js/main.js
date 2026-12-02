import { initUIEventListeners, buildLegend } from './ui.js?v=2';
import { initRenderer } from './render.js?v=2';
import { connect } from './network.js?v=2';

window.addEventListener('load', () => {
    initUIEventListeners();
    buildLegend();
    initRenderer();
    connect(window.location.host);
});
