import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import App from './App';
import { Access } from './Access';
import './styles.css';

createRoot(document.getElementById('root')).render(
  <StrictMode><Access Workspace={App} /></StrictMode>,
);
