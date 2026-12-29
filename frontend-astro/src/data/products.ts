export interface ProductItem {
  id: 'voice-agent' | 'stt' | 'tts' | 'agents' | 'edge' | 'docs';
  name: string;
  tagline: string;
  description: string;
  href: string;
  status: 'live' | 'soon';
  iconColor: 'indigo' | 'green' | 'orange' | 'slate';
}

export const PRODUCTS: ProductItem[] = [
  {
    id: 'voice-agent',
    name: 'Voice Agents',
    tagline: 'Conversational AI',
    description:
      'Talk directly with our real-time voice studio featuring live audio reactivity, interruption control, and instant transcripts.',
    href: '/products/voice-agent.html',
    status: 'live',
    iconColor: 'indigo',
  },
  {
    id: 'stt',
    name: 'Speech to Text',
    tagline: 'Streaming transcription',
    description:
      'Low-latency speech recognition tuned for crisp turn detection and accurate transcripts over slow connections.',
    href: '/#showcase',
    status: 'soon',
    iconColor: 'green',
  },
  {
    id: 'tts',
    name: 'Text to Speech',
    tagline: 'Natural voice synthesis',
    description:
      'Expressive, lightweight voice synthesis streamed directly to the browser without heavy client payloads.',
    href: '/#showcase',
    status: 'soon',
    iconColor: 'orange',
  },
  {
    id: 'agents',
    name: 'Agents Platform',
    tagline: 'AI for Work',
    description:
      'Connect business context, tools, and workflows so teams can automate decisions and actions faster.',
    href: '/#showcase',
    status: 'soon',
    iconColor: 'green',
  },
  {
    id: 'edge',
    name: 'DevCorp Edge',
    tagline: 'Low-bandwidth delivery',
    description:
      'Zero-JS static shells, immutable asset caching, and automatic Caddy TLS termination for instant loads.',
    href: '/#architecture',
    status: 'live',
    iconColor: 'slate',
  },
  {
    id: 'docs',
    name: 'Document AI',
    tagline: 'Digitise and extract docs',
    description:
      'Parse structured and unstructured documents into clean machine-readable JSON for downstream agents.',
    href: '/#showcase',
    status: 'soon',
    iconColor: 'orange',
  },
];

export const NAV_LINKS = [
  { label: 'Platform', href: '/#showcase' },
  { label: 'Architecture', href: '/#architecture' },
  { label: 'Methods', href: '/#methods' },
];
