/* What the parts of the page share: the latest answers of the server, and which page is open. */
export const state = {
  tab: "overview",
  live: null, // /api/live, with means of ten seconds for the numbers that move all the time
  snapshot: null, // /api/snapshot
  policy: null, // /api/policy
  trends: null, // /api/trends
  timeline: null, // /api/timeline
};
